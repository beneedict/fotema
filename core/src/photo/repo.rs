// SPDX-FileCopyrightText: © 2024 David Bliss
//
// SPDX-License-Identifier: GPL-3.0-or-later

use crate::FlatpakPathBuf;
use crate::ScannedFile;
use crate::path_encoding;
use crate::people::model::{DetectedFace, FaceDetectionCandidate, FaceId, Rect};
use crate::photo::model::{ExportFace, FaceTagExportPicture, Orientation, Picture, PictureId};

use super::Metadata;
use super::metadata;
use super::model::MotionPhotoVideo;
use super::motion_photo;
use anyhow::{Result, bail};
use rusqlite;
use rusqlite::Row;
use rusqlite::params;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tracing::error;

/// Repository of picture metadata.
/// Repository is backed by a Sqlite database.
#[derive(Debug, Clone)]
pub struct Repository {
    /// Base path to library
    library_base_dir: FlatpakPathBuf,

    /// Base path cache directory for motion photo videos
    cache_dir_base_path: PathBuf,

    /// Base path cache directory for motion photo videos
    data_dir_base_path: PathBuf,

    /// Connection to backing Sqlite database.
    con: Arc<Mutex<rusqlite::Connection>>,
}

impl Repository {
    /// Builds a Repository and creates operational tables.
    pub fn open(
        library_base_dir: &FlatpakPathBuf,
        cache_dir_base_path: &Path,
        data_dir_base_path: &Path,
        con: Arc<Mutex<rusqlite::Connection>>,
    ) -> Result<Repository> {
        if !library_base_dir.sandbox_path.is_dir() {
            bail!("{:?} is not a directory", library_base_dir);
        }

        let repo = Repository {
            library_base_dir: library_base_dir.clone(),
            cache_dir_base_path: cache_dir_base_path.into(),
            data_dir_base_path: data_dir_base_path.into(),
            con,
        };

        Ok(repo)
    }

    pub fn add_metadatas(&mut self, pics: Vec<(PictureId, Metadata)>) -> Result<()> {
        let mut con = self.con.lock().unwrap();
        let tx = con.transaction()?;

        {
            let mut update_pictures = tx.prepare_cached(
                "UPDATE pictures
                SET
                    metadata_version = ?2,
                    exif_created_ts = ?3,
                    exif_modified_ts = ?4,
                    is_selfie = ?5,
                    content_id = ?6,
                    orientation = ?7,
                    fs_created_ts = ?8,
                    fs_modified_ts = ?9
                WHERE picture_id = ?1",
            )?;

            let mut update_geo = tx.prepare_cached(
                "INSERT INTO pictures_geo (
                    picture_id,
                    latitude,
                    longitude
                ) VALUES (
                    ?1, ?2, ?3
                ) ON CONFLICT (picture_id) DO UPDATE SET
                    latitude = ?2,
                    longitude = ?3
                ",
            )?;

            for (picture_id, metadata) in pics {
                update_pictures.execute(params![
                    picture_id.id(),
                    metadata::VERSION,
                    metadata.exif_created_at,
                    metadata.exif_modified_at,
                    metadata.is_selfie(),
                    metadata.content_id,
                    metadata.orientation.map(|x| x as u8),
                    metadata.fs_created_at,
                    metadata.fs_modified_at,
                ])?;

                if let Some(location) = metadata.location {
                    // Belts and braces.
                    // SQLite will treat a "nan" (not-a-number) as a null and cause
                    // the not-null constraint to be violated.
                    let latitude = location.latitude.to_f64_safe();
                    let longitude = location.longitude.to_f64_safe();
                    if latitude.is_some() && longitude.is_some() {
                        update_geo.execute(params![picture_id.id(), latitude, longitude,])?;
                    }
                }
            }
        }

        tx.commit()?;
        Ok(())
    }

    pub fn mark_broken(&mut self, picture_id: &PictureId) -> Result<()> {
        let mut con = self.con.lock().unwrap();
        let tx = con.transaction()?;

        {
            let mut stmt = tx.prepare_cached(
                "UPDATE pictures
                SET
                    is_broken = TRUE
                WHERE picture_id = ?1",
            )?;

            stmt.execute(params![picture_id.id(),])?;
        }

        tx.commit()?;
        Ok(())
    }

    /// Add all Pictures received from a vector.
    pub fn add_all(&mut self, pics: &Vec<ScannedFile>) -> Result<()> {
        let mut con = self.con.lock().unwrap();
        let tx = con.transaction()?;

        // Create a scope to make borrowing of tx not be an error.
        {
            let mut pic_insert_stmt = tx.prepare_cached(
                "INSERT INTO pictures (
                    picture_path_b64,
                    picture_path_lossy,
                    link_path_b64,
                    link_path_lossy,
                    insert_ts
                ) VALUES (
                    ?1, ?2, ?3, ?4, CURRENT_TIMESTAMP
                ) ON CONFLICT(picture_path_b64) DO NOTHING",
            )?;

            for scanned_file in pics {
                if let ScannedFile::Photo(path) = scanned_file {
                    // convert to relative path before saving to database
                    let picture_path = path.strip_prefix(&self.library_base_dir.sandbox_path)?;
                    let picture_path_b64 = path_encoding::to_base64(picture_path);

                    // Path without suffix so sibling pictures and videos can be related
                    let link_path = picture_path
                        .file_stem()
                        .and_then(|x| x.to_str())
                        .expect("Must exist");

                    let link_path = picture_path.with_file_name(link_path);
                    let link_path_b64 = path_encoding::to_base64(&link_path);

                    pic_insert_stmt.execute(params![
                        picture_path_b64,
                        picture_path.to_string_lossy(),
                        link_path_b64,
                        link_path.to_string_lossy(),
                    ])?;
                } else {
                    error!("Expected a photo, but got: {:?}", scanned_file);
                }
            }
        }

        tx.commit()?;
        Ok(())
    }

    /// Gets all pictures in the repository, in ascending order of modification timestamp.
    pub fn all(&self) -> Result<Vec<Picture>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare(
            "SELECT
                    pictures.picture_id,
                    pictures.picture_path_b64,
                    COALESCE(
                        pictures.exif_created_ts,
                        pictures.exif_modified_ts,
                        pictures.fs_created_ts,
                        pictures.fs_modified_ts,
                        pictures.insert_ts
                      ) AS ordering_ts,
                    pictures.is_selfie
                FROM pictures
                WHERE COALESCE(is_broken, FALSE) IS FALSE
                ORDER BY ordering_ts ASC",
        )?;

        let result = stmt
            .query_map([], |row| self.to_picture(row))?
            .flatten()
            .collect();

        Ok(result)
    }

    /// Gets all pictures that haven't had their metadata extracted.
    /// Will return all pictures that are not broken and have a metadata version
    /// lower than the current metadata scanner.
    pub fn find_need_metadata_update(&self) -> Result<Vec<Picture>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare(
            "SELECT
                    pictures.picture_id,
                    pictures.picture_path_b64,
                    COALESCE(
                        pictures.exif_created_ts,
                        pictures.exif_modified_ts,
                        pictures.fs_created_ts,
                        pictures.fs_modified_ts,
                        pictures.insert_ts
                      ) AS ordering_ts,
                    pictures.is_selfie
                FROM pictures
                WHERE metadata_version < ?1
                AND COALESCE(is_broken, FALSE) IS FALSE
                ORDER BY ordering_ts ASC",
        )?;

        let result = stmt
            .query_map([metadata::VERSION], |row| self.to_picture(row))?
            .flatten()
            .collect();

        Ok(result)
    }

    /// Gets all pictures that haven't been inspected for containing a motion photo.
    pub fn find_need_motion_photo_extract(&self) -> Result<Vec<Picture>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare(
            "SELECT
                    pictures.picture_id,
                    pictures.picture_path_b64,
                    COALESCE(
                        pictures.exif_created_ts,
                        pictures.exif_modified_ts,
                        pictures.fs_created_ts,
                        pictures.fs_modified_ts,
                        pictures.insert_ts
                      ) AS ordering_ts,
                    pictures.is_selfie
                FROM pictures
                FULL OUTER JOIN motion_photos USING (picture_id)
                WHERE COALESCE(motion_photos.extract_version, 0) < ?1
                AND COALESCE(is_broken, FALSE) IS FALSE",
        )?;

        let result = stmt
            .query_map([motion_photo::VERSION], |row| self.to_picture(row))?
            .flatten()
            .collect();

        Ok(result)
    }

    /// Gets paths of files to delete when a picture is no longer present.
    pub fn find_files_to_cleanup(&self, picture_id: PictureId) -> Result<Vec<PathBuf>> {
        let con = self.con.lock().unwrap();
        let mut stmt =
            con.prepare("SELECT root_name, path FROM pictures_cleanup WHERE picture_id = ?1")?;

        let result = stmt
            .query_map([picture_id.id()], |row| self.to_cleanup_path(row))?
            .flatten()
            .collect();

        Ok(result)
    }

    pub fn add_motion_photo_video(
        &mut self,
        picture_id: &PictureId,
        video: Option<MotionPhotoVideo>,
    ) -> Result<()> {
        let mut con = self.con.lock().unwrap();
        let tx = con.transaction()?;

        {
            if let Some(video) = video {
                let mut stmt = tx.prepare(
                    "INSERT INTO motion_photos (
                        picture_id,
                        extract_version,
                        video_path,
                        duration_millis,
                        video_codec,
                        rotation,
                        transcoded_path
                    ) VALUES (
                        ?1, ?2, ?3, ?4, ?5, ?6, ?7
                    ) ON CONFLICT (picture_id) DO UPDATE SET
                        extract_version = ?2,
                        video_path = ?3,
                        duration_millis = ?4,
                        video_codec = ?5,
                        rotation = ?6,
                        transcoded_path = ?7
                    ",
                )?;

                // convert to relative path before saving to database
                // path relative to cache directory so no need to base64 encode
                let video_path = video.path.strip_prefix(&self.cache_dir_base_path).ok();
                let transcoded_path = video
                    .transcoded_path
                    .as_ref()
                    .and_then(|x| x.strip_prefix(&self.cache_dir_base_path).ok());

                stmt.execute(params![
                    picture_id.id(),
                    motion_photo::VERSION,
                    video_path.as_ref().map(|p| p.to_str()),
                    video.duration.map(|x| x.num_milliseconds()),
                    video.video_codec,
                    video.rotation,
                    transcoded_path.as_ref().map(|p| p.to_string_lossy()),
                ])?;
            } else {
                let mut stmt = tx.prepare(
                    "INSERT INTO motion_photos (
                    picture_id,
                    extract_version,
                    video_path,
                    duration_millis,
                    video_codec,
                    transcoded_path
                ) VALUES (
                    ?1, ?2, NULL, NULL, NULL, NULL
                ) ON CONFLICT (picture_id) DO UPDATE SET
                    extract_version = ?2,
                    video_path = NULL,
                    duration_millis = NULL,
                    video_codec = NULL,
                    transcoded_path = NULL
                ",
                )?;

                stmt.execute(params![picture_id.id(), motion_photo::VERSION,])?;
            }
        }

        tx.commit()?;
        Ok(())
    }

    fn to_picture(&self, row: &Row<'_>) -> rusqlite::Result<Picture> {
        let picture_id = row.get("picture_id").map(PictureId::new)?;

        let relative_path: String = row.get("picture_path_b64")?;
        let relative_path = path_encoding::from_base64(&relative_path)
            .map_err(|_| rusqlite::Error::InvalidQuery)?;

        let sandbox_path = self.library_base_dir.sandbox_path.join(&relative_path);
        let host_path = self.library_base_dir.host_path.join(&relative_path);

        let ordering_ts = row.get("ordering_ts").expect("must have ordering_ts");
        let is_selfie = row.get("is_selfie").ok();

        std::result::Result::Ok(Picture {
            picture_id,
            path: FlatpakPathBuf::build(host_path, sandbox_path),
            ordering_ts,
            is_selfie,
        })
    }

    fn to_cleanup_path(&self, row: &Row<'_>) -> rusqlite::Result<PathBuf> {
        let root_name: String = row.get("root_name")?;

        row.get("path")
            .and_then(|p: String| match root_name.as_str() {
                // FIXME what about thumbnail path?
                "cache" => std::result::Result::Ok(self.cache_dir_base_path.join(p)),
                "data" => std::result::Result::Ok(self.data_dir_base_path.join(p)),
                _ => Err(rusqlite::Error::InvalidPath(p.into())),
            })
    }

    pub fn remove(&mut self, picture_id: PictureId) -> Result<()> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare("DELETE FROM pictures WHERE picture_id = ?1")?;

        stmt.execute([picture_id.id()])?;

        Ok(())
    }

    /// Find all people and associated face.
    /// FIXME move to people repo
    pub fn find_people_for_thumbnails(&self) -> Result<Vec<(FlatpakPathBuf, DetectedFace)>> {
        let con = self.con.lock().unwrap();

        // NOTE: this is non-standard SQL that might not work in DBs that aren't SQLite.
        let mut stmt = con.prepare(
            "SELECT
                face_id,
                detected_at,

                is_source_original,
                pictures.picture_path_b64 AS picture_path_b64,

                bounds_path,
                faces.thumbnail_path AS thumbnail_path,

                bounds_x,
                bounds_y,
                bounds_width,
                bounds_height,

                right_eye_x,
                right_eye_y,

                left_eye_x,
                left_eye_y,

                nose_x,
                nose_y,

                right_mouth_corner_x,
                right_mouth_corner_y,

                left_mouth_corner_x,
                left_mouth_corner_y,

                confidence
            FROM  pictures_faces AS faces
            INNER JOIN pictures USING (picture_id)
            WHERE faces.person_id IS NOT NULL
            AND faces.is_thumbnail IS TRUE",
        )?;

        let result: Vec<(FlatpakPathBuf, DetectedFace)> = stmt
            .query_map([], |row| {
                Ok((self.to_library_path(row)?, self.to_detected_face(row)?))
            })?
            .flatten()
            .collect();

        Ok(result)
    }

    /// Unnamed, non-ignored detected faces together with their picture id,
    /// path, and orientation, for pictures whose XMP face tags have not yet
    /// been imported. Ordered by picture so callers can group consecutive rows.
    pub fn find_unnamed_faces_with_pictures(
        &self,
    ) -> Result<Vec<(PictureId, FlatpakPathBuf, Option<Orientation>, DetectedFace)>> {
        let con = self.con.lock().unwrap();

        // NOTE: this is non-standard SQL that might not work in DBs that aren't SQLite.
        let mut stmt = con.prepare(
            "SELECT
                faces.picture_id AS picture_id,
                face_id,
                detected_at,

                is_source_original,
                pictures.picture_path_b64 AS picture_path_b64,
                pictures.orientation AS orientation,

                bounds_path,
                faces.thumbnail_path AS thumbnail_path,

                bounds_x,
                bounds_y,
                bounds_width,
                bounds_height,

                right_eye_x,
                right_eye_y,

                left_eye_x,
                left_eye_y,

                nose_x,
                nose_y,

                right_mouth_corner_x,
                right_mouth_corner_y,

                left_mouth_corner_x,
                left_mouth_corner_y,

                confidence
            FROM  pictures_faces AS faces
            INNER JOIN pictures USING (picture_id)
            WHERE faces.person_id IS NULL
            AND faces.is_ignored IS FALSE
            AND pictures.face_tags_imported = 0
            ORDER BY faces.picture_id",
        )?;

        let result: Vec<(PictureId, FlatpakPathBuf, Option<Orientation>, DetectedFace)> = stmt
            .query_map([], |row| {
                let picture_id = row.get("picture_id").map(PictureId::new)?;
                let orientation = row
                    .get::<_, Option<u32>>("orientation")?
                    .map(Orientation::from);
                Ok((
                    picture_id,
                    self.to_library_path(row)?,
                    orientation,
                    self.to_detected_face(row)?,
                ))
            })?
            .flatten()
            .collect();

        Ok(result)
    }

    /// Replace the cached XMP face regions for the given pictures (read once
    /// during enrich, alongside EXIF). Each entry's existing regions are cleared
    /// first so re-enriching a picture refreshes them.
    pub fn add_face_tags(
        &mut self,
        items: &[(PictureId, Vec<crate::photo::face_tags::FaceTag>)],
    ) -> Result<()> {
        let mut con = self.con.lock().unwrap();
        let tx = con.transaction()?;
        {
            let mut delete =
                tx.prepare_cached("DELETE FROM pictures_face_tags WHERE picture_id = ?1")?;
            let mut insert = tx.prepare_cached(
                "INSERT INTO pictures_face_tags (picture_id, name, center_x) VALUES (?1, ?2, ?3)",
            )?;
            for (picture_id, tags) in items {
                delete.execute(params![picture_id.id()])?;
                for tag in tags {
                    insert.execute(params![picture_id.id(), tag.name, tag.center_x])?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Cached XMP face regions for a picture (for matching to detected faces).
    pub fn find_face_tags(
        &self,
        picture_id: PictureId,
    ) -> Result<Vec<crate::photo::face_tags::FaceTag>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare_cached(
            "SELECT name, center_x FROM pictures_face_tags WHERE picture_id = ?1",
        )?;
        let rows = stmt.query_map(params![picture_id.id()], |row| {
            Ok(crate::photo::face_tags::FaceTag {
                name: row.get(0)?,
                center_x: row.get(1)?,
                // The table keeps only the name and the centre. A caller that
                // needs the full area reads the sidecar or the photo again.
                area: None,
            })
        })?;
        Ok(rows.flatten().collect())
    }

    /// Find the pictures whose person names Fotema has not yet written to a
    /// sidecar file. The result gives one entry for each picture, with every
    /// face that this computer detected in that picture (named or not).
    ///
    /// A picture with no detected face is also in the result, with an empty
    /// face list. The export then removes the regions that Fotema wrote
    /// before, because the user has taken the person away.
    pub fn find_pictures_for_face_tag_export(&self) -> Result<Vec<FaceTagExportPicture>> {
        let con = self.con.lock().unwrap();

        let mut stmt = con.prepare(
            "SELECT
                pictures.picture_id AS picture_id,
                pictures.picture_path_b64 AS picture_path_b64,
                pictures.orientation AS orientation,
                CASE WHEN faces.is_confirmed = 1 THEN people.name ELSE NULL END AS person_name,
                faces.is_source_original AS is_source_original,
                faces.bounds_x, faces.bounds_y, faces.bounds_width, faces.bounds_height
            FROM pictures
            LEFT JOIN pictures_faces AS faces
                ON faces.picture_id = pictures.picture_id
                AND faces.is_ignored IS FALSE
            LEFT JOIN people
                ON people.person_id = faces.person_id
                AND people.is_ignored = 0
            WHERE pictures.face_tags_exported = 0
            ORDER BY pictures.picture_id",
        )?;

        struct FaceTagExportRow {
            picture_id: PictureId,
            path: FlatpakPathBuf,
            orientation: Option<Orientation>,
            face: Option<ExportFace>,
        }

        let rows: Vec<FaceTagExportRow> = stmt
            .query_map([], |row| {
                let picture_id = row.get("picture_id").map(PictureId::new)?;
                let path = self.to_library_path(row)?;
                let orientation = row
                    .get::<_, Option<u32>>("orientation")?
                    .map(Orientation::from);
                // A picture without a detected face gives NULL for the join.
                let bounds_x: Option<f32> = row.get("bounds_x")?;
                let face = match bounds_x {
                    Some(x) => Some(ExportFace {
                        name: row.get("person_name")?,
                        bounds: Rect {
                            x,
                            y: row.get("bounds_y")?,
                            width: row.get("bounds_width")?,
                            height: row.get("bounds_height")?,
                        },
                        is_source_original: row.get("is_source_original")?,
                    }),
                    None => None,
                };
                Ok(FaceTagExportRow {
                    picture_id,
                    path,
                    orientation,
                    face,
                })
            })?
            .flatten()
            .collect();

        let mut groups: Vec<FaceTagExportPicture> = Vec::new();
        for row in rows {
            match groups.last_mut() {
                Some(last) if last.picture_id == row.picture_id => {
                    if let Some(face) = row.face {
                        last.faces.push(face);
                    }
                }
                _ => groups.push(FaceTagExportPicture {
                    picture_id: row.picture_id,
                    path: row.path,
                    orientation: row.orientation,
                    faces: row.face.into_iter().collect(),
                }),
            }
        }

        Ok(groups)
    }

    /// Mark pictures whose person names Fotema has written to a sidecar file.
    pub fn mark_face_tags_exported(&mut self, picture_ids: &[PictureId]) -> Result<()> {
        let mut con = self.con.lock().unwrap();
        let tx = con.transaction()?;
        {
            let mut stmt = tx.prepare_cached(
                "UPDATE pictures SET face_tags_exported = 1 WHERE picture_id = ?1",
            )?;
            for id in picture_ids {
                stmt.execute(params![id.id()])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Clear the "face tags imported" marker on every picture so the next
    /// recognition pass re-matches person tags for the whole library
    /// (retrospective re-scan, e.g. after tagging photos in another app).
    pub fn reset_face_tags_imported(&mut self) -> Result<()> {
        let con = self.con.lock().unwrap();
        con.execute("UPDATE pictures SET face_tags_imported = 0", [])?;
        Ok(())
    }

    /// Mark pictures as having had their XMP face tags imported, so the import
    /// does not re-read them on the next launch.
    pub fn mark_face_tags_imported(&mut self, picture_ids: &[PictureId]) -> Result<()> {
        let mut con = self.con.lock().unwrap();
        let tx = con.transaction()?;
        {
            let mut stmt = tx.prepare_cached(
                "UPDATE pictures SET face_tags_imported = 1 WHERE picture_id = ?1",
            )?;
            for id in picture_ids {
                stmt.execute(params![id.id()])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    fn to_library_path(&self, row: &Row<'_>) -> rusqlite::Result<FlatpakPathBuf> {
        let relative_path: String = row.get("picture_path_b64")?;
        let relative_path = path_encoding::from_base64(&relative_path)
            .map_err(|_| rusqlite::Error::InvalidQuery)?;

        let sandbox_path = self.library_base_dir.sandbox_path.join(&relative_path);
        let host_path = self.library_base_dir.host_path.join(&relative_path);

        std::result::Result::Ok(FlatpakPathBuf {
            host_path,
            sandbox_path,
        })
    }

    /// FIXME a copy-n-paste from people repo :-()
    fn to_detected_face(&self, row: &Row<'_>) -> rusqlite::Result<DetectedFace> {
        let face_id = row.get("face_id").map(FaceId::new)?;

        let face_path = row
            .get("bounds_path")
            .map(|p: String| self.data_dir_base_path.join(p))?;

        let thumbnail_path = row
            .get("thumbnail_path")
            .map(|p: String| self.data_dir_base_path.join(p))?;

        let bounds = Rect {
            x: row.get("bounds_x")?,
            y: row.get("bounds_y")?,
            width: row.get("bounds_width")?,
            height: row.get("bounds_height")?,
        };

        let right_eye_x = row.get("right_eye_x")?;
        let right_eye_y = row.get("right_eye_y")?;

        let left_eye_x = row.get("left_eye_x")?;
        let left_eye_y = row.get("left_eye_y")?;

        let nose_x = row.get("nose_x")?;
        let nose_y = row.get("nose_y")?;

        let right_mouth_corner_x = row.get("right_mouth_corner_x")?;
        let right_mouth_corner_y = row.get("right_mouth_corner_y")?;

        let left_mouth_corner_x = row.get("left_mouth_corner_x")?;
        let left_mouth_corner_y = row.get("left_mouth_corner_y")?;

        let confidence = row.get("confidence")?;

        let detected_at = row.get("detected_at")?;

        let is_source_original: bool = row.get("is_source_original")?;

        let face = DetectedFace {
            face_id,
            face_path,
            small_thumbnail_path: thumbnail_path,
            is_source_original,
            bounds,
            right_eye: (right_eye_x, right_eye_y),
            left_eye: (left_eye_x, left_eye_y),
            nose: (nose_x, nose_y),
            right_mouth_corner: (right_mouth_corner_x, right_mouth_corner_y),
            left_mouth_corner: (left_mouth_corner_x, left_mouth_corner_y),
            confidence,
            detected_at,
        };

        std::result::Result::Ok(face)
    }

    /// Pictures that need a face-detection scan for `detector`. A scan whose
    /// detector name starts with `detector` counts as done, so a
    /// `yunet+fallback` scan satisfies a `yunet` query. Without this, every
    /// fallback-scanned picture would be queued for another YuNet pass.
    pub fn find_face_detection_candidates(
        &self,
        detector: &str,
    ) -> Result<Vec<FaceDetectionCandidate>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare(
            "SELECT
                    pictures.picture_id,
                    pictures.picture_path_b64,
                    COALESCE(
                        pictures.exif_created_ts,
                        pictures.exif_modified_ts,
                        pictures.fs_created_ts,
                        pictures.fs_modified_ts,
                        pictures.insert_ts
                    ) AS ordering_ts
                FROM pictures
                LEFT OUTER JOIN pictures_face_scans USING (picture_id)
                WHERE (
                    pictures_face_scans.picture_id IS NULL
                    OR (
                        pictures_face_scans.detector != ?1
                        AND pictures_face_scans.detector NOT LIKE ?2
                    )
                )
                AND COALESCE(pictures.is_broken, FALSE) IS FALSE
                ORDER BY ordering_ts DESC",
        )?;

        let result = stmt
            .query_map(params![detector, format!("{detector}+%")], |row| {
                self.to_face_detection_candidate(row)
            })?
            .flatten()
            .collect();

        Ok(result)
    }

    /// Pictures that YuNet scanned without finding a face. The optional
    /// BlazeFace+MTCNN fallback pass re-checks these when the machine is idle.
    ///
    /// A fallback scan changes the detector to `yunet+fallback`, so a picture
    /// is re-checked at most once (until it is scanned by a new primary
    /// detector).
    pub fn find_face_detection_fallback_candidates(&self) -> Result<Vec<FaceDetectionCandidate>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare(
            "SELECT
                    pictures.picture_id,
                    pictures.picture_path_b64,
                    COALESCE(
                        pictures.exif_created_ts,
                        pictures.exif_modified_ts,
                        pictures.fs_created_ts,
                        pictures.fs_modified_ts,
                        pictures.insert_ts
                    ) AS ordering_ts
                FROM pictures
                INNER JOIN pictures_face_scans USING (picture_id)
                WHERE pictures_face_scans.detector = 'yunet'
                AND pictures_face_scans.face_count = 0
                AND COALESCE(pictures.is_broken, FALSE) IS FALSE
                ORDER BY ordering_ts DESC",
        )?;

        let result = stmt
            .query_map([], |row| self.to_face_detection_candidate(row))?
            .flatten()
            .collect();

        Ok(result)
    }

    /// The BlazeFace+MTCNN fallback candidate for one picture, if YuNet
    /// scanned it without finding a face.
    pub fn get_face_detection_fallback_candidate(
        &self,
        picture_id: &PictureId,
    ) -> Result<Option<FaceDetectionCandidate>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare(
            "SELECT
                    pictures.picture_id,
                    pictures.picture_path_b64
                FROM pictures
                INNER JOIN pictures_face_scans USING (picture_id)
                WHERE pictures.picture_id = ?1
                AND pictures_face_scans.detector = 'yunet'
                AND pictures_face_scans.face_count = 0
                AND COALESCE(pictures.is_broken, FALSE) IS FALSE",
        )?;

        let result = stmt
            .query_map([picture_id.id()], |row| {
                self.to_face_detection_candidate(row)
            })?
            .flatten()
            .nth(0);

        Ok(result)
    }

    /// Gets all pictures that haven't been scanned for faces.
    /// This method is not on the people repo because I don't what that repo
    /// to need a pic_base_dir.
    /// FIXME move to people repo
    pub fn get_face_detection_candidate(
        &self,
        picture_id: &PictureId,
    ) -> Result<Option<FaceDetectionCandidate>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare(
            "SELECT
                    pictures.picture_id,
                    pictures.picture_path_b64
                FROM pictures
                WHERE pictures.picture_id = ?1",
        )?;

        let result = stmt
            .query_map([picture_id.id()], |row| {
                self.to_face_detection_candidate(row)
            })?
            .flatten()
            .nth(0);

        Ok(result)
    }

    /// Pictures that still need a CLIP embedding for `model_name` (none stored, or
    /// only one for a different/older model). Reuses [`FaceDetectionCandidate`] for
    /// the (picture_id, path) pair — `thumbnail_hash()` locates the cached
    /// thumbnail that the CLIP image encoder reads. Additive: pictures already
    /// embedded for the current model are skipped, so re-runs are cheap.
    pub fn find_clip_embedding_candidates(
        &self,
        model_name: &str,
    ) -> Result<Vec<FaceDetectionCandidate>> {
        let con = self.con.lock().unwrap();
        let mut stmt = con.prepare(
            "SELECT
                    pictures.picture_id,
                    pictures.picture_path_b64
                FROM pictures
                LEFT OUTER JOIN pictures_clip_embeddings
                    ON pictures_clip_embeddings.picture_id = pictures.picture_id
                    AND pictures_clip_embeddings.model_name = ?1
                WHERE pictures_clip_embeddings.picture_id IS NULL
                AND COALESCE(pictures.is_broken, FALSE) IS FALSE",
        )?;

        let result = stmt
            .query_map([model_name], |row| self.to_face_detection_candidate(row))?
            .flatten()
            .collect();

        Ok(result)
    }

    /// FIXME move to people repo
    fn to_face_detection_candidate(
        &self,
        row: &Row<'_>,
    ) -> rusqlite::Result<FaceDetectionCandidate> {
        let picture_id = row.get("picture_id").map(PictureId::new)?;

        let relative_path = row
            .get("picture_path_b64")
            .ok()
            .and_then(|x: String| path_encoding::from_base64(&x).ok());

        let host_path = relative_path
            .as_ref()
            .map(|x| self.library_base_dir.host_path.join(x));

        let sandbox_path = relative_path.map(|x| self.library_base_dir.sandbox_path.join(x));

        Ok(FaceDetectionCandidate {
            picture_id,
            path: FlatpakPathBuf::build(
                host_path.expect("Must have host path"),
                sandbox_path.expect("Must have sandbox path"),
            ),
        })
    }
}
