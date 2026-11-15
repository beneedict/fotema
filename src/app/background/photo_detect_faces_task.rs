// SPDX-FileCopyrightText: © 2024 David Bliss
//
// SPDX-License-Identifier: GPL-3.0-or-later

use anyhow::*;
use rayon::prelude::*;
use relm4::Reducer;
use relm4::Worker;
use relm4::prelude::*;

use std::path::PathBuf;
use std::result::Result::Ok;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use futures::executor::block_on;
use tracing::{error, info};

use fotema_core::machine_learning::face_extractor::{
    FaceExtractor, FaceExtractorBuilder, FaceExtractorMode,
};
use fotema_core::people;
use fotema_core::people::FaceDetectionCandidate;
use fotema_core::photo;
use fotema_core::photo::PictureId;
use fotema_core::thumbnailify::Thumbnailer;

use crate::app::SettingsState;
use crate::app::components::progress_monitor::{ProgressMonitor, ProgressMonitorInput, TaskName};
use deadpool::managed;

/// Detector marker for the primary YuNet pass. A scan whose marker starts
/// with this value counts as primary-scanned, so `yunet+fallback` pictures
/// are not queued for another YuNet pass.
const PRIMARY_DETECTOR: &str = "yunet";

/// Detector marker for pictures that went through the BlazeFace+MTCNN
/// fallback. This keeps them out of the fallback candidate query.
const FALLBACK_DETECTOR: &str = "yunet+fallback";

/// Check whether the machine became busy every this many fallback photos.
const FALLBACK_IDLE_CHECK_INTERVAL: usize = 10;

/// CPU utilisation (0.0 to 1.0) below which the fallback may run.
const IDLE_MAX_UTILISATION: f32 = 0.35;

/// The fallback is only worthwhile when there are fewer runnable threads than
/// CPU cores. On a 1-core machine that means a single runnable thread.
const IDLE_RUNNING_FACTOR: f32 = 1.0;

#[derive(Debug)]
enum PoolError {
    Fail,
}

struct FaceDetectorPoolManager {
    face_extractor_builder: FaceExtractorBuilder,
}

impl managed::Manager for FaceDetectorPoolManager {
    type Type = FaceExtractor;
    type Error = Error;

    async fn create(&self) -> Result<FaceExtractor, Error> {
        self.face_extractor_builder.build()
    }

    async fn recycle(
        &self,
        _: &mut FaceExtractor,
        _: &managed::Metrics,
    ) -> managed::RecycleResult<Error> {
        Ok(())
    }
}

type FaceDetectorPool = managed::Pool<FaceDetectorPoolManager>;

#[derive(Debug)]
pub enum PhotoDetectFacesTaskInput {
    DetectForAllPictures,
    DetectForOnePicture(PictureId),
}

#[derive(Debug)]
pub enum PhotoDetectFacesTaskOutput {
    // Face detection has started.
    Started,

    // Face detection has completed
    Completed,
}

#[derive(Clone)]
pub struct PhotoDetectFacesTask {
    // Stop flag
    stop: Arc<AtomicBool>,

    /// Base directory for storing photo faces and face thumbnails
    faces_base_dir: PathBuf,

    /// Cache directory that holds the YuNet/BlazeFace/MTCNN models
    cache_dir: PathBuf,

    thumbnailer: Thumbnailer,

    photo_repo: photo::Repository,
    people_repo: people::Repository,

    /// Read at the start of each scan so a changed fallback preference applies
    /// to the next run.
    settings_state: SettingsState,

    progress_monitor: Arc<Reducer<ProgressMonitor>>,
}

impl PhotoDetectFacesTask {
    fn fallback_enabled(&self) -> bool {
        self.settings_state.read().face_detection_fallback
    }

    fn detect_for_one(&self, sender: ComponentSender<Self>, picture_id: PictureId) -> Result<()> {
        let Some(candidate) = self.photo_repo.get_face_detection_candidate(&picture_id)? else {
            return Err(anyhow!("No file to scan"));
        };

        let _ = sender.output(PhotoDetectFacesTaskOutput::Started);

        let found = self.detect_primary(vec![candidate])?;

        // Only re-check a new photo with the heavy fallback when YuNet found
        // nothing and the machine is quiet. The fallback query is cheap and
        // also rejects pictures that YuNet found faces in.
        if found == 0 && self.fallback_enabled() && !self.stop.load(Ordering::Relaxed) {
            if let Some(candidate) = self
                .photo_repo
                .get_face_detection_fallback_candidate(&picture_id)?
            {
                if candidate.path.sandbox_path.exists() && machine_is_idle() {
                    self.detect_fallback(vec![candidate])?;
                }
            }
        }

        let _ = sender.output(PhotoDetectFacesTaskOutput::Completed);
        Ok(())
    }

    fn detect_for_all(&self, sender: ComponentSender<Self>) -> Result<()> {
        let primary: Vec<FaceDetectionCandidate> = self
            .photo_repo
            .find_face_detection_candidates(PRIMARY_DETECTOR)?
            .into_iter()
            .filter(|candidate| candidate.path.sandbox_path.exists())
            .collect();

        let mut started = false;

        if !primary.is_empty() {
            let _ = sender.output(PhotoDetectFacesTaskOutput::Started);
            started = true;
            self.detect_primary(primary)?;
        }

        if self.fallback_enabled() && !self.stop.load(Ordering::Relaxed) {
            let fallback: Vec<FaceDetectionCandidate> = self
                .photo_repo
                .find_face_detection_fallback_candidates()?
                .into_iter()
                .filter(|candidate| candidate.path.sandbox_path.exists())
                .collect();

            if !fallback.is_empty() {
                if machine_is_idle() {
                    if !started {
                        let _ = sender.output(PhotoDetectFacesTaskOutput::Started);
                    }
                    self.detect_fallback(fallback)?;
                } else {
                    info!(
                        "Machine is busy; skipping BlazeFace+MTCNN fallback for {} photos",
                        fallback.len()
                    );
                }
            }
        }

        let _ = sender.output(PhotoDetectFacesTaskOutput::Completed);
        Ok(())
    }

    /// Run the primary rotating-YuNet pass. YuNet runs on every new photo,
    /// regardless of the fallback setting.
    fn detect_primary(&self, candidates: Vec<FaceDetectionCandidate>) -> Result<usize> {
        let count = candidates.len();
        if count == 0 {
            return Ok(0);
        }

        info!("Found {} photos as candidates for YuNet face detection", count);
        self.progress_monitor
            .emit(ProgressMonitorInput::Start(TaskName::DetectFaces, count));

        let result = self.run_primary_pass(candidates);

        // Always complete the progress bar, even when model creation or a
        // database query failed early.
        self.progress_monitor.emit(ProgressMonitorInput::Complete);

        result
    }

    fn run_primary_pass(&self, candidates: Vec<FaceDetectionCandidate>) -> Result<usize> {
        let start = std::time::Instant::now();
        let count = candidates.len();

        // Must build face extractor here rather than in Bootstrap's init
        // function because the model may be downloaded on creation and that
        // must not happen on the main thread.
        let face_extractor_builder = FaceExtractorBuilder::new(
            &self.faces_base_dir,
            self.thumbnailer.clone(),
            &self.cache_dir,
            FaceExtractorMode::YuNetPrimary,
        )?;

        // Create one detector before using the object pool and parallel
        // processing, otherwise multiple threads try to download/write the
        // same model file. Propagate a download/build failure instead of
        // marking every photo as broken.
        face_extractor_builder.build()?;

        let detector_pool_manager = FaceDetectorPoolManager {
            face_extractor_builder,
        };
        // Bound the pool: each FaceExtractor holds an OpenCV detector. A small
        // pool keeps a few detectors warm without oversubscribing the CPU.
        let pool_size = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(2);
        let detector_pool = FaceDetectorPool::builder(detector_pool_manager)
            .max_size(pool_size)
            .build()?;

        let found = AtomicUsize::new(0);

        candidates
            .par_iter()
            .take_any_while(|_| !self.stop.load(Ordering::Relaxed))
            .for_each(|candidate| {
                let mut repo = self.people_repo.clone();

                let old_faces = match self.people_repo.find_faces_for_picture(&candidate.picture_id) {
                    Ok(faces) => faces,
                    Err(e) => {
                        error!("Failed to load existing faces: {:?}", e);
                        Vec::new()
                    }
                };

                let result = block_on(async {
                    match detector_pool.get().await {
                        Ok(mut detector) => detector.extract_faces(&candidate).await,
                        Err(e) => Err(anyhow!("Failed to acquire face detector: {e:?}")),
                    }
                })
                .and_then(|faces| {
                    let face_count = faces.len();
                    repo.replace_face_scans(
                        &candidate.picture_id,
                        &faces,
                        PRIMARY_DETECTOR,
                        &old_faces,
                    )?;
                    Ok(face_count)
                });

                match result {
                    Ok(face_count) => {
                        found.fetch_add(face_count, Ordering::Relaxed);
                    }
                    Err(e) => {
                        error!(
                            "Failed detecting faces: Photo path: {:?}. Error: {:?}",
                            candidate.path.sandbox_path, e
                        );
                        let _ = repo.mark_face_scan_broken(&candidate.picture_id);
                    }
                }

                self.progress_monitor.emit(ProgressMonitorInput::Advance);
            });

        let found = found.load(Ordering::Relaxed);
        info!(
            "Detected {} faces in {} photos with YuNet in {} seconds.",
            found,
            count,
            start.elapsed().as_secs()
        );

        Ok(found)
    }

    /// Run the idle-only BlazeFace+MTCNN fallback, sequentially. Only photos
    /// where YuNet found no face are passed in; only detections both fallback
    /// detectors agree on are stored.
    fn detect_fallback(&self, candidates: Vec<FaceDetectionCandidate>) -> Result<()> {
        let count = candidates.len();
        if count == 0 {
            return Ok(());
        }

        self.progress_monitor
            .emit(ProgressMonitorInput::Start(TaskName::DetectFaces, count));

        let result = self.run_fallback_pass(&candidates);

        self.progress_monitor.emit(ProgressMonitorInput::Complete);

        result
    }

    fn run_fallback_pass(&self, candidates: &[FaceDetectionCandidate]) -> Result<()> {
        let start = std::time::Instant::now();

        let face_extractor_builder = FaceExtractorBuilder::new(
            &self.faces_base_dir,
            self.thumbnailer.clone(),
            &self.cache_dir,
            FaceExtractorMode::BlazeFaceMtcnnFallback,
        )?;

        // Build once and run sequentially: this pass is deliberately not
        // parallel so it stays out of the way of whatever else the user is
        // doing.
        let mut extractor = face_extractor_builder.build()?;

        let mut scanned = 0usize;
        let mut found = 0usize;

        for (index, candidate) in candidates.iter().enumerate() {
            if self.stop.load(Ordering::Relaxed) {
                info!("Stop requested; ending BlazeFace+MTCNN fallback");
                break;
            }

            // The user may switch the fallback off while this long pass is
            // running. Stop at the next photo instead of finishing the queue.
            if !self.fallback_enabled() {
                info!("BlazeFace+MTCNN fallback disabled; stopping");
                break;
            }

            if index > 0
                && index % FALLBACK_IDLE_CHECK_INTERVAL == 0
                && !machine_is_idle()
            {
                info!(
                    "Machine became busy; stopping BlazeFace+MTCNN fallback after {} photos",
                    index
                );
                break;
            }

            let mut repo = self.people_repo.clone();

            let old_faces = match self.people_repo.find_faces_for_picture(&candidate.picture_id) {
                Ok(faces) => faces,
                Err(e) => {
                    error!("Failed to load existing faces: {:?}", e);
                    Vec::new()
                }
            };

            let result = block_on(extractor.extract_faces(candidate)).and_then(|faces| {
                let face_count = faces.len();
                repo.replace_face_scans(
                    &candidate.picture_id,
                    &faces,
                    FALLBACK_DETECTOR,
                    &old_faces,
                )?;
                Ok(face_count)
            });

            match result {
                Ok(face_count) => {
                    scanned += 1;
                    found += face_count;
                }
                Err(e) => {
                    error!(
                        "Failed detecting fallback faces: Photo path: {:?}. Error: {:?}",
                        candidate.path.sandbox_path, e
                    );
                    let _ = repo.mark_face_scan_broken(&candidate.picture_id);
                }
            }

            self.progress_monitor.emit(ProgressMonitorInput::Advance);
        }

        info!(
            "BlazeFace+MTCNN fallback scanned {} photos, found {} faces in {} seconds.",
            scanned,
            found,
            start.elapsed().as_secs()
        );

        Ok(())
    }
}

/// Read (busy, total) CPU jiffies from `/proc/stat`.
fn read_cpu_times() -> Option<(u64, u64)> {
    let stat = std::fs::read_to_string("/proc/stat").ok()?;
    let line = stat.lines().next()?;
    let mut fields = line.split_whitespace();

    if fields.next()? != "cpu" {
        return None;
    }

    let values: Vec<u64> = fields.filter_map(|field| field.parse().ok()).collect();
    if values.len() < 5 {
        return None;
    }

    // user, nice, system, idle, iowait, irq, softirq, steal, ...
    let idle = values[3] + values[4];
    let total: u64 = values.iter().sum();

    Some((total.saturating_sub(idle), total))
}

/// Returns true when the machine looks quiet enough for the heavy
/// BlazeFace+MTCNN fallback. Samples CPU utilisation for half a second and
/// checks the number of runnable threads from `/proc/loadavg`.
fn machine_is_idle() -> bool {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1) as f32;

    let Some((busy_before, total_before)) = read_cpu_times() else {
        // Without CPU statistics the fallback cannot prove that the machine
        // is idle. Do not run it.
        return false;
    };

    std::thread::sleep(std::time::Duration::from_millis(500));

    let Some((busy_after, total_after)) = read_cpu_times() else {
        return false;
    };

    let total = total_after.saturating_sub(total_before);
    let busy = busy_after.saturating_sub(busy_before);
    if total == 0 {
        return false;
    }

    let utilisation = busy as f32 / total as f32;

    let Some(running) = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|loadavg| {
            let field = loadavg.split_whitespace().nth(3)?;
            field.split('/').next()?.parse::<usize>().ok()
        })
    else {
        return false;
    };

    utilisation < IDLE_MAX_UTILISATION && running as f32 <= cores * IDLE_RUNNING_FACTOR
}

impl Worker for PhotoDetectFacesTask {
    type Init = (
        Arc<AtomicBool>,
        PathBuf,
        PathBuf,
        Thumbnailer,
        photo::Repository,
        people::Repository,
        SettingsState,
        Arc<Reducer<ProgressMonitor>>,
    );
    type Input = PhotoDetectFacesTaskInput;
    type Output = PhotoDetectFacesTaskOutput;

    fn init(
        (
            stop,
            faces_base_dir,
            cache_dir,
            thumbnailer,
            photo_repo,
            people_repo,
            settings_state,
            progress_monitor,
        ): Self::Init,
        _sender: ComponentSender<Self>,
    ) -> Self {
        PhotoDetectFacesTask {
            stop,
            faces_base_dir,
            cache_dir,
            thumbnailer,
            photo_repo,
            people_repo,
            settings_state,
            progress_monitor,
        }
    }

    fn update(&mut self, msg: Self::Input, sender: ComponentSender<Self>) {
        match msg {
            PhotoDetectFacesTaskInput::DetectForAllPictures => {
                info!("Extracting faces for all pictures...");
                let this = self.clone();

                // Avoid runtime panic from calling block_on
                rayon::spawn(move || {
                    if let Err(e) = this.detect_for_all(sender.clone()) {
                        error!("Failed to extract photo faces: {}", e);
                        // detect_for_all() failed before sending Completed;
                        // signal it anyway so the task queue keeps advancing.
                        let _ = sender.output(PhotoDetectFacesTaskOutput::Completed);
                    }
                });
            }

            PhotoDetectFacesTaskInput::DetectForOnePicture(picture_id) => {
                info!("Extracting faces for one picture...");
                let this = self.clone();

                // Avoid runtime panic from calling block_on
                rayon::spawn(move || {
                    if let Err(e) = this.detect_for_one(sender.clone(), picture_id) {
                        error!("Failed to extract photo faces: {}", e);
                        let _ = sender.output(PhotoDetectFacesTaskOutput::Completed);
                    }
                });
            }
        };
    }
}
