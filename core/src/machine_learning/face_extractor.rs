// SPDX-FileCopyrightText: © 2024 David Bliss
//
// SPDX-License-Identifier: GPL-3.0-or-later

use crate::machine_learning::ort_env;
use crate::people::FaceDetectionCandidate;
use crate::texture_utils;
use crate::thumbnailify::{ThumbnailSize, Thumbnailer};

use anyhow::*;

use super::nms::Nms;
use super::yunet::RotatingYuNetDetector;

use std::path::{Path, PathBuf};
use std::result::Result::Ok;

use ndarray::ArrayViewD;
use rust_faces::{
    BlazeFaceParams, Face as DetectedFace, FaceDetection, FaceDetectorBuilder, ToArray3,
};

use image::DynamicImage;
use tracing::{debug, error, info};

/// Save a face crop in the selected preview format (JPEG by default, PNG when
/// the user selects it in Preferences).
fn save_face_image(img: &DynamicImage, path: &Path, quality: u8) {
    if let Err(e) = crate::thumbnailify::save_preview_image(img, path, quality) {
        error!("Failed encoding face image {:?}: {}", path, e);
    }
}

#[derive(Debug, Clone)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[derive(Debug, Clone)]
pub struct Face {
    /// Path to thumbnail generated from face bounds.
    /// Normalized to be square and expanded to capture the whole head.
    pub thumbnail_path: PathBuf,

    /// Image cropped from bounds returned by face detection algorithm
    pub bounds_path: PathBuf,

    /// Bounds of detected face.
    pub bounds: Rect,

    /// Confidence (0.0 to 1.0) that the detected face is actually a face.
    pub confidence: f32,

    /// Facial landmarks.
    /// I _think_ this is right eye, left eye, nose, right mouth corner, left mouth corner.
    /// Note that left/right are from the subject's perspective, not the observer.
    landmarks: Option<Vec<(f32, f32)>>,

    /// Name of model that detected this face.
    pub model_name: String,
}

impl Face {
    /// Construct a detected face. Used by detectors and tests.
    pub fn new(
        thumbnail_path: PathBuf,
        bounds_path: PathBuf,
        bounds: Rect,
        confidence: f32,
        landmarks: Option<Vec<(f32, f32)>>,
        model_name: String,
    ) -> Self {
        Self {
            thumbnail_path,
            bounds_path,
            bounds,
            confidence,
            landmarks,
            model_name,
        }
    }

    fn landmark(&self, index: usize) -> Option<(f32, f32)> {
        self.landmarks
            .as_ref()
            .filter(|x| x.len() == 5)
            .map(|x| (x[index].0, x[index].1))
    }

    pub fn right_eye(&self) -> Option<(f32, f32)> {
        self.landmark(0)
    }

    pub fn left_eye(&self) -> Option<(f32, f32)> {
        self.landmark(1)
    }

    pub fn nose(&self) -> Option<(f32, f32)> {
        self.landmark(2)
    }

    pub fn right_mouth_corner(&self) -> Option<(f32, f32)> {
        self.landmark(3)
    }

    pub fn left_mouth_corner(&self) -> Option<(f32, f32)> {
        self.landmark(4)
    }
}

/// Detector configuration for one face-extraction pass.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FaceExtractorMode {
    /// Rotating YuNet. Runs on every new photo and is the primary detector.
    YuNetPrimary,
    /// BlazeFace + MTCNN agreement fallback for photos where YuNet found no
    /// faces. Only run when the machine is idle.
    BlazeFaceMtcnnFallback,
}

pub struct FaceExtractor {
    faces_base_path: PathBuf,
    thumbnail_base_path: PathBuf,

    thumbnailer: Thumbnailer,

    mode: FaceExtractorMode,

    detectors: Vec<(Box<dyn rust_faces::FaceDetector>, String)>,
}

pub struct FaceExtractorBuilder {
    faces_base_path: PathBuf,
    thumbnail_base_path: PathBuf,
    thumbnailer: Thumbnailer,
    cache_dir: PathBuf,
    mode: FaceExtractorMode,
}

impl FaceExtractorBuilder {
    pub fn new(
        base_path: &Path,
        thumbnailer: Thumbnailer,
        cache_dir: &Path,
        mode: FaceExtractorMode,
    ) -> Result<FaceExtractorBuilder> {
        let faces_base_path = PathBuf::from(base_path).join("faces");
        let _ = std::fs::create_dir_all(&faces_base_path)?;

        let thumbnail_base_path = PathBuf::from(base_path)
            .join("face_thumbnails")
            .join("small");
        let _ = std::fs::create_dir_all(&thumbnail_base_path)?;

        Ok(FaceExtractorBuilder {
            faces_base_path,
            thumbnail_base_path,
            thumbnailer,
            cache_dir: PathBuf::from(cache_dir),
            mode,
        })
    }

    pub fn build(&self) -> Result<FaceExtractor> {
        let mut detectors: Vec<(Box<dyn rust_faces::FaceDetector>, String)> = vec![];

        match self.mode {
            FaceExtractorMode::YuNetPrimary => {
                // YuNet needs no ONNX Runtime environment; it runs through
                // OpenCV and its model lives in the cache directory.
                let yunet = RotatingYuNetDetector::new(&self.cache_dir)?;
                detectors.push((Box::new(yunet), "yunet".into()));
            }
            FaceExtractorMode::BlazeFaceMtcnnFallback => {
                // Both fallback detectors use ONNX Runtime. The environment is
                // shared with CLIP and face recognition.
                let env = ort_env::shared_environment()?;

                let blaze_face_default = FaceDetectorBuilder::new(FaceDetection::BlazeFace640(
                    BlazeFaceParams::default(),
                ))
                .download()
                .build(env)?;
                detectors.push((blaze_face_default, "blaze_face_640_default".into()));

                // MTCNN is slower than BlazeFace (image-pyramid cascade) but
                // finds small/background faces. It only runs as part of the
                // idle fallback and only detections both detectors agree on
                // are kept.
                let mtcnn = FaceDetectorBuilder::new(FaceDetection::MtCnn(
                    rust_faces::MtCnnParams::default(),
                ))
                .download()
                .build(env)?;
                detectors.push((mtcnn, "mtcnn".into()));
            }
        }

        Ok(FaceExtractor {
            faces_base_path: self.faces_base_path.clone(),
            thumbnail_base_path: self.thumbnail_base_path.clone(),
            thumbnailer: self.thumbnailer.clone(),
            mode: self.mode,
            detectors,
        })
    }
}

impl FaceExtractor {
    /// Identify faces in a photo and return a vector of paths of extracted face images.
    pub async fn extract_faces(&mut self, candidate: &FaceDetectionCandidate) -> Result<Vec<Face>> {
        info!("Detecting faces in {:?}", candidate.path.host_path);

        let thumbnail_hash = candidate.thumbnail_hash();

        let image_path = self
            .thumbnailer
            .get_thumbnail_hash_output(&thumbnail_hash, ThumbnailSize::XLarge);

        let original_image = Self::open_image(&image_path).await?;

        let image = original_image.clone().into_rgb8().into_array3();

        let faces: Vec<(DetectedFace, String)> = match self.mode {
            FaceExtractorMode::YuNetPrimary => self.detect_with_all(image.view().into_dyn()),
            FaceExtractorMode::BlazeFaceMtcnnFallback => {
                self.detect_fallback_agreement(image.view().into_dyn())
            }
        };

        // Use "non-maxima suppression" to remove duplicate matches.
        let nms = Nms::default();
        let faces = nms.suppress_non_maxima(faces);

        debug!(
            "Picture {} has {} faces.",
            candidate.picture_id,
            faces.len()
        );

        let scan_id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();

        let faces = faces
            .into_iter()
            .enumerate()
            .map(|(index, (f, model_name))| {
                // Extract face and save to thumbnail.
                // The bounding box is pretty tight, so make it a bit bigger.
                // Also, make the box a square.

                let longest: f32 = if f.rect.width < f.rect.height {
                    f.rect.width
                } else {
                    f.rect.height
                };

                // Capture a bit more of the head/shoulders so faces are easier
                // to recognise in the "unknown people" view.
                let mut longest = longest * 1.8;
                let mut half_longest = longest / 2.0;

                let (centre_x, centre_y) = Self::centre(&f);

                // Normalize thumbnail to be a square.
                if (original_image.width() as f32) < centre_x + half_longest {
                    half_longest = original_image.width() as f32 - centre_x;
                    longest = half_longest * 2.0;
                }
                if (original_image.height() as f32) < centre_y + half_longest {
                    half_longest = original_image.height() as f32 - centre_y;
                    longest = half_longest * 2.0;
                }

                if centre_x < half_longest {
                    half_longest = centre_x;
                    longest = half_longest * 2.0;
                }

                if centre_y < half_longest {
                    half_longest = centre_y;
                    longest = half_longest * 2.0;
                }

                // Don't panic when x or y would be < zero
                let mut x = centre_x - half_longest;
                if x < 0.0 {
                    x = 0.0;
                }
                let mut y = centre_y - half_longest;
                if y < 0.0 {
                    y = 0.0;
                }

                // FIXME use fast_image_resize instead of image-rs
                let thumbnail =
                    original_image.crop_imm(x as u32, y as u32, longest as u32, longest as u32);

                // Stored at 200px (= the widest "unknown people" avatar) so the
                // grid stays sharp; the 64px picture-view overlay downscales it.
                let thumbnail = thumbnail.thumbnail(200, 200);
                let thumbnail_path = self.thumbnail_base_path.join(format!(
                    "{}_{}_{}.{}",
                    &thumbnail_hash,
                    index,
                    scan_id,
                    crate::thumbnailify::current_format().extension()
                ));
                // Display-only crop: standard JPEG quality is fine.
                save_face_image(&thumbnail, &thumbnail_path, 82);

                let bounds = Rect {
                    x: f.rect.x,
                    y: f.rect.y,
                    width: f.rect.width,
                    height: f.rect.height,
                };

                let bounds_img = original_image.crop_imm(
                    bounds.x as u32,
                    bounds.y as u32,
                    bounds.width as u32,
                    bounds.height as u32,
                );

                let bounds_path = self.faces_base_path.join(format!(
                    "{}_{}_{}.{}",
                    &thumbnail_hash,
                    index,
                    scan_id,
                    crate::thumbnailify::current_format().extension()
                ));
                // This crop is fed to SFace for recognition, so keep quality
                // high to avoid perturbing the embeddings.
                save_face_image(&bounds_img, &bounds_path, 95);

                Face {
                    thumbnail_path,
                    bounds_path,
                    bounds,
                    confidence: f.confidence,
                    landmarks: f.landmarks,
                    model_name,
                }
            })
            .collect();

        Ok(faces)
    }

    /// Run every configured detector and merge the results. Used by the YuNet
    /// primary pass (a single detector).
    fn detect_with_all(&mut self, image: ArrayViewD<u8>) -> Vec<(DetectedFace, String)> {
        let mut faces = vec![];
        for (detector, name) in self.detectors.iter_mut() {
            match detector.detect(image.clone()) {
                Ok(detected) => {
                    faces.extend(detected.into_iter().map(|f| (f, name.clone())));
                }
                Err(e) => error!("Failed extracting faces with {name}: {e:?}"),
            }
        }
        faces
    }

    /// Run BlazeFace and MTCNN and keep only faces both detectors found. The
    /// agreement requirement is the false-positive cross-check for the
    /// fallback pass: a pattern, hand, or other single-detector artefact is
    /// dropped, while a real face is normally found by both models.
    ///
    /// This is not a species classifier. Both detectors also fire on some dog
    /// and cat faces, so an animal face can pass the agreement check.
    fn detect_fallback_agreement(&mut self, image: ArrayViewD<u8>) -> Vec<(DetectedFace, String)> {
        let mut per_detector: Vec<Vec<DetectedFace>> = Vec::with_capacity(self.detectors.len());

        for (detector, name) in self.detectors.iter_mut() {
            match detector.detect(image.clone()) {
                Ok(faces) => per_detector.push(faces),
                Err(e) => {
                    error!("Failed extracting fallback faces with {name}: {e:?}");
                    per_detector.push(Vec::new());
                }
            }
        }

        let (Some(blaze), Some(mtcnn)) = (per_detector.first(), per_detector.get(1)) else {
            return Vec::new();
        };

        Self::agree(blaze, mtcnn)
            .into_iter()
            .map(|f| (f, "blazeface+mtcnn".into()))
            .collect()
    }

    /// Greedy one-to-one matching between two detector results. A pair is
    /// accepted when the boxes overlap sufficiently or their centres are very
    /// close (the models produce slightly different box sizes). The match with
    /// the strongest score wins; the box with the higher confidence is kept.
    fn agree(blaze: &[DetectedFace], mtcnn: &[DetectedFace]) -> Vec<DetectedFace> {
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (i, a) in blaze.iter().enumerate() {
            for (j, b) in mtcnn.iter().enumerate() {
                let score = Self::agreement_score(&a.rect, &b.rect);
                if score > 0.0 {
                    pairs.push((score, i, j));
                }
            }
        }

        pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut used_blaze = vec![false; blaze.len()];
        let mut used_mtcnn = vec![false; mtcnn.len()];
        let mut agreed = Vec::new();

        for (_, i, j) in pairs {
            if used_blaze[i] || used_mtcnn[j] {
                continue;
            }
            used_blaze[i] = true;
            used_mtcnn[j] = true;

            agreed.push(if blaze[i].confidence >= mtcnn[j].confidence {
                blaze[i].clone()
            } else {
                mtcnn[j].clone()
            });
        }

        agreed
    }

    fn agreement_score(a: &rust_faces::Rect, b: &rust_faces::Rect) -> f32 {
        const MIN_IOU: f32 = 0.3;
        const MAX_CENTRE_DISTANCE: f32 = 0.5;

        let iou = a.iou(b);
        if iou >= MIN_IOU {
            return iou;
        }

        let ax = a.x + a.width / 2.0;
        let ay = a.y + a.height / 2.0;
        let bx = b.x + b.width / 2.0;
        let by = b.y + b.height / 2.0;
        let distance = ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt();
        let scale = a.width.min(a.height).min(b.width).min(b.height);

        if scale > 0.0 && distance <= scale * MAX_CENTRE_DISTANCE {
            // Close centres, slightly different box sizes. Rank below a real
            // box overlap so the strongest IoU pair wins.
            MIN_IOU - 0.01
        } else {
            0.0
        }
    }

    /// Computes the centre of a face.
    fn centre(f: &DetectedFace) -> (f32, f32) {
        if let Some((right_eye, left_eye)) = f
            .landmarks
            .as_ref()
            .filter(|l| l.len() >= 2)
            .map(|l| (l[0], l[1]))
        {
            // If we have landmarks, then the first two are the right and left eyes.
            // Use the midpoint between the eyes as the centre of the thumbnail.
            let x = (right_eye.0 + left_eye.0) / 2.0;
            let y = (right_eye.1 + left_eye.1) / 2.0;
            (x, y)
        } else {
            let x = f.rect.x + (f.rect.width / 2.0);
            let y = f.rect.y + (f.rect.height / 2.0);
            (x, y)
        }
    }

    async fn open_image(source_path: &Path) -> Result<DynamicImage> {
        let file = gio::File::for_path(source_path);

        let loader = glycin::Loader::new(file);
        let mut image = loader.load().await?;
        let frame = image.next_frame().await?;
        let image = texture_utils::texture_to_rgba(frame.texture())?;
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(x: f32, y: f32, width: f32, height: f32, confidence: f32) -> DetectedFace {
        DetectedFace {
            rect: rust_faces::Rect {
                x,
                y,
                width,
                height,
            },
            confidence,
            landmarks: None,
        }
    }

    #[test]
    fn agreement_keeps_faces_found_by_both_detectors() {
        let blaze = vec![face(10.0, 10.0, 50.0, 50.0, 0.9)];
        let mtcnn = vec![face(12.0, 11.0, 48.0, 49.0, 0.8)];

        let agreed = FaceExtractor::agree(&blaze, &mtcnn);
        assert_eq!(agreed.len(), 1);
        assert_eq!(agreed[0].confidence, 0.9);
    }

    #[test]
    fn agreement_drops_single_detector_faces() {
        let blaze = vec![face(10.0, 10.0, 50.0, 50.0, 0.9)];
        let mtcnn = vec![face(200.0, 200.0, 50.0, 50.0, 0.8)];

        assert!(FaceExtractor::agree(&blaze, &mtcnn).is_empty());
    }

    #[test]
    fn test_find_faces() {
        let dir = env!("CARGO_MANIFEST_DIR");
        // let image_path = Path::new(dir).join("resources/test/Sandow.jpg");
        let image_path = Path::new(
            "/var/home/david/Pictures/Ente/Recents/0400B8FC-B0FB-413A-BDDA-428499E5905C.JPG",
        );
        let base_face_path = Path::new(".");
        /*
        let extractor = FaceExtractor::build(&base_face_path).unwrap();
        extractor
            .extract_faces(&PictureId::new(0), &image_path)
            .await
            .unwrap();
            */
    }
}
