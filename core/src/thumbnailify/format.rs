// SPDX-FileCopyrightText: © 2026 Benedikt Nimmervoll
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicU8, Ordering};

use image::{DynamicImage, ImageEncoder};

/// On-disk format for generated preview images (thumbnails and face crops).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum ThumbnailFormat {
    /// Small files and fast loading. Lossy; no alpha channel.
    #[default]
    Jpeg,
    /// Lossless; supports alpha; XDG thumbnail format. Much larger files.
    Png,
}

impl ThumbnailFormat {
    pub fn extension(&self) -> &'static str {
        match self {
            Self::Jpeg => "jpg",
            Self::Png => "png",
        }
    }

    pub fn other_extension(&self) -> &'static str {
        match self {
            Self::Jpeg => "png",
            Self::Png => "jpg",
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Jpeg => "Jpeg",
            Self::Png => "Png",
        }
    }

    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "Jpeg" | "JPEG" | "jpg" | "jpeg" => Some(Self::Jpeg),
            "Png" | "PNG" | "png" => Some(Self::Png),
            _ => None,
        }
    }
}

// 0 = JPEG, 1 = PNG. A process-global value keeps every cloned Thumbnailer and
// background task on the same format without threading a setting through every
// call site. The setting is read once at startup and updated immediately when
// the user changes it.
static CURRENT: AtomicU8 = AtomicU8::new(0);

pub fn current() -> ThumbnailFormat {
    match CURRENT.load(Ordering::Relaxed) {
        1 => ThumbnailFormat::Png,
        _ => ThumbnailFormat::Jpeg,
    }
}

pub fn set_current(format: ThumbnailFormat) {
    CURRENT.store(
        match format {
            ThumbnailFormat::Jpeg => 0,
            ThumbnailFormat::Png => 1,
        },
        Ordering::Relaxed,
    );
}

/// Save a preview image in the format indicated by the path extension. JPEG
/// flattens to RGB; PNG keeps the alpha channel. `jpeg_quality` is ignored for
/// PNG. Choosing by path keeps mixed caches correct: an old `.jpg` face crop is
/// still written as JPEG after the user switches new previews to PNG.
pub fn save_preview_image(
    image: &DynamicImage,
    path: &std::path::Path,
    jpeg_quality: u8,
) -> image::ImageResult<()> {
    let is_png = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));
    if is_png {
        let rgba = image.to_rgba8();
        let file = std::fs::File::create(path)?;
        let encoder = image::codecs::png::PngEncoder::new(std::io::BufWriter::new(file));
        encoder.write_image(
            rgba.as_raw(),
            rgba.width(),
            rgba.height(),
            image::ExtendedColorType::Rgba8,
        )
    } else {
        let rgb = image.to_rgb8();
        let file = std::fs::File::create(path)?;
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(
            std::io::BufWriter::new(file),
            jpeg_quality,
        );
        encoder.encode(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            image::ExtendedColorType::Rgb8,
        )
    }
}
