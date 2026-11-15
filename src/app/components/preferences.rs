// SPDX-FileCopyrightText: © 2024 David Bliss
//
// SPDX-License-Identifier: GPL-3.0-or-later

use ashpd::{WindowIdentifier, desktop::file_chooser::OpenFileRequest};

use relm4::adw::prelude::*;
use relm4::gtk;
use relm4::prelude::*;

use gtk::glib;

use tracing::{error, info};

use crate::app::AlbumSort;
use crate::app::FaceDetectionMode;
use crate::app::{Settings, SettingsState};
use crate::fl;
use crate::host_path;
use fotema_core::FlatpakPathBuf;
use fotema_core::thumbnailify::ThumbnailFormat;
use std::path::PathBuf;

pub struct PreferencesDialog {
    parent: adw::ApplicationWindow,
    dialog: adw::PreferencesDialog,
    album_sort: adw::ComboRow,
    min_face_px_row: adw::ComboRow,
    preview_format_row: adw::ComboRow,

    settings_state: SettingsState,

    // Preference values
    settings: Settings,
}

impl PreferencesDialog {
    pub fn is_face_detection_active(&self) -> bool {
        self.settings.face_detection_mode == FaceDetectionMode::On
    }

    pub fn picture_base_dir_host_path(&self) -> String {
        self.settings
            .library_base_dir
            .host_path
            .to_string_lossy()
            .to_string()
    }
}

#[derive(Debug)]
pub enum PreferencesInput {
    /// Show the preferences dialog.
    Present,

    /// Changed settings received.
    SettingsChanged(Settings),

    /// Send updated settings
    UpdateShowSelfies(bool),

    UpdateFaceDetectionMode(FaceDetectionMode),

    UpdateFaceDetectionFallback(bool),

    UpdateMinFacePx(u32),

    UpdatePreviewFormat(ThumbnailFormat),

    UpdateFaceRecognitionAuto(bool),

    /// Enable or disable reading and writing XMP face tags.
    UpdateXmpFaceTags(bool),

    /// Write person names to the XMP sidecar files.
    UpdateWriteFaceTags(bool),

    UpdateProcessMotionPhotos(bool),

    Sort(AlbumSort),

    ChoosePicturesDir,
}

// Note that some settings update through the shared state, and others through output messages.
/// Should probably make this consistent or draw a clear line between what updates when.
#[derive(Debug)]
pub enum PreferencesOutput {
    /// Start face detection right now.
    EnableFaceDetection,

    /// Process motion photos right now.
    ProcessMotionPhotos,

    /// XMP face tags were enabled: import names and write the sidecars now.
    XmpFaceTagsEnabled,
}

#[relm4::component(pub async)]
impl SimpleAsyncComponent for PreferencesDialog {
    type Init = (SettingsState, adw::ApplicationWindow);
    type Input = PreferencesInput;
    type Output = PreferencesOutput;

    view! {
        adw::PreferencesDialog {
            set_title: &fl!("prefs-title"),
            add = &adw::PreferencesPage {

                add = &adw::PreferencesGroup {
                    set_title: &fl!("prefs-library-section", "title"),
                    set_description: Some(&fl!("prefs-library-section", "description")),

                    adw::ActionRow {
                        set_title: &fl!("prefs-library-section-pictures-dir", "title"),

                        #[watch]
                        set_subtitle: &model.picture_base_dir_host_path(),

                        add_suffix = &gtk::Button {
                            set_valign: gtk::Align::Center,
                            set_icon_name: "folder-open-symbolic",
                            set_tooltip_text: Some(&fl!("prefs-library-section-pictures-dir", "tooltip")),
                            connect_clicked => PreferencesInput::ChoosePicturesDir,
                        }
                    }
                },

                add = &adw::PreferencesGroup {
                    set_title: &fl!("prefs-albums-section"),
                    set_description: Some(&fl!("prefs-albums-section", "description")),

                    adw::SwitchRow {
                        set_title: &fl!("prefs-albums-selfies"),
                        set_subtitle: &fl!("prefs-albums-selfies", "subtitle"),

                        #[watch]
                        set_active: model.settings.show_selfies,

                        connect_active_notify[sender] => move |switch| {
                            let _ = sender.input_sender().send(PreferencesInput::UpdateShowSelfies(switch.is_active()));
                        },
                    },

                    #[local_ref]
                    album_sort_row -> adw::ComboRow {
                        set_title: &fl!("prefs-albums-chronological-sort"),
                        set_subtitle: &fl!("prefs-albums-chronological-sort", "subtitle"),

                        connect_selected_item_notify[sender] => move |row| {
                            let mode = AlbumSort::from_repr(row.selected()).unwrap_or_default();
                            let _ = sender.input_sender().send(PreferencesInput::Sort(mode));
                        }
                    }
                },
                add = &adw::PreferencesGroup {
                    set_title: &fl!("prefs-processing-section"),
                    set_description: Some(&fl!("prefs-processing-section", "description")),


                    #[local_ref]
                    face_detection_mode_row -> adw::SwitchRow {
                        set_title: &fl!("prefs-processing-face-detection"),
                        set_subtitle: &fl!("prefs-processing-face-detection", "subtitle"),

                        #[watch]
                        set_active: model.is_face_detection_active(),

                        connect_active_notify[sender] => move |switch| {
                            let mode = if switch.is_active() {
                                FaceDetectionMode::On
                            } else {
                                FaceDetectionMode::Off
                            };
                            let _ = sender.input_sender().send(PreferencesInput::UpdateFaceDetectionMode(mode));
                        },
                    },

                    adw::SwitchRow {
                        set_title: &fl!("prefs-processing-face-detection-fallback"),
                        set_subtitle: &fl!("prefs-processing-face-detection-fallback", "subtitle"),

                        #[watch]
                        set_active: model.settings.face_detection_fallback,

                        #[watch]
                        set_sensitive: model.is_face_detection_active(),

                        connect_active_notify[sender] => move |switch| {
                            let _ = sender.input_sender().send(PreferencesInput::UpdateFaceDetectionFallback(switch.is_active()));
                        },
                    },

                    #[local_ref]
                    min_face_px_row -> adw::ComboRow {
                        set_title: &fl!("prefs-processing-min-face-px"),
                        set_subtitle: &fl!("prefs-processing-min-face-px", "subtitle"),

                        #[watch]
                        set_sensitive: model.is_face_detection_active(),

                        connect_selected_item_notify[sender] => move |row| {
                            let value = match row.selected() {
                                0 => 24,
                                1 => 32,
                                3 => 64,
                                _ => 48,
                            };
                            let _ = sender.input_sender().send(PreferencesInput::UpdateMinFacePx(value));
                        },
                    },

                    #[local_ref]
                    preview_format_row -> adw::ComboRow {
                        set_title: &fl!("prefs-processing-preview-format"),
                        set_subtitle: &fl!("prefs-processing-preview-format", "subtitle"),

                        connect_selected_item_notify[sender] => move |row| {
                            let format = if row.selected() == 1 {
                                ThumbnailFormat::Png
                            } else {
                                ThumbnailFormat::Jpeg
                            };
                            let _ = sender.input_sender().send(PreferencesInput::UpdatePreviewFormat(format));
                        },
                    },

                    adw::SwitchRow {
                        set_title: &fl!("prefs-processing-recognition-auto"),
                        set_subtitle: &fl!("prefs-processing-recognition-auto", "subtitle"),

                        #[watch]
                        set_active: model.settings.face_recognition_auto,

                        connect_active_notify[sender] => move |switch| {
                            let _ = sender.input_sender().send(PreferencesInput::UpdateFaceRecognitionAuto(switch.is_active()));
                        },
                    },

                    adw::SwitchRow {
                        set_title: &fl!("prefs-processing-xmp-face-tags"),
                        set_subtitle: &fl!("prefs-processing-xmp-face-tags", "subtitle"),

                        #[watch]
                        set_active: model.settings.xmp_face_tags,

                        connect_active_notify[sender] => move |switch| {
                            let _ = sender.input_sender().send(PreferencesInput::UpdateXmpFaceTags(switch.is_active()));
                        },
                    },

                    adw::SwitchRow {
                        set_title: &fl!("prefs-processing-write-face-tags"),
                        set_subtitle: &fl!("prefs-processing-write-face-tags", "subtitle"),

                        #[watch]
                        set_active: model.settings.write_face_tags,

                        #[watch]
                        set_sensitive: model.settings.xmp_face_tags,

                        connect_active_notify[sender] => move |switch| {
                            let _ = sender.input_sender().send(PreferencesInput::UpdateWriteFaceTags(switch.is_active()));
                        },
                    },

                    adw::SwitchRow {
                        set_title: &fl!("prefs-processing-motion-photos"),
                        set_subtitle: &fl!("prefs-processing-motion-photos", "subtitle"),

                        #[watch]
                        set_active: model.settings.process_motion_photos,

                        connect_active_notify[sender] => move |switch| {
                            let _ = sender.input_sender().send(PreferencesInput::UpdateProcessMotionPhotos(switch.is_active()));
                        },
                    },

                },
            }
        }
    }

    async fn init(
        (settings_state, parent): Self::Init,
        dialog: Self::Root,
        sender: AsyncComponentSender<Self>,
    ) -> AsyncComponentParts<Self> {
        settings_state.subscribe(sender.input_sender(), |settings| {
            PreferencesInput::SettingsChanged(settings.clone())
        });

        let face_detection_mode_row = adw::SwitchRow::builder()
            .active(settings_state.read().face_detection_mode == FaceDetectionMode::On)
            .build();

        let min_face_px_row = adw::ComboRow::new();
        let min_face_px_options = gtk::StringList::new(&[
            &fl!("prefs-processing-min-face-px-24"),
            &fl!("prefs-processing-min-face-px-32"),
            &fl!("prefs-processing-min-face-px-48"),
            &fl!("prefs-processing-min-face-px-64"),
        ]);
        min_face_px_row.set_model(Some(&min_face_px_options));

        let preview_format_row = adw::ComboRow::new();
        let preview_format_options = gtk::StringList::new(&[
            &fl!("prefs-processing-preview-format-jpeg"),
            &fl!("prefs-processing-preview-format-png"),
        ]);
        preview_format_row.set_model(Some(&preview_format_options));

        let album_sort_row = adw::ComboRow::new();
        let list = gtk::StringList::new(&[
            &fl!("prefs-albums-chronological-sort", "ascending"),
            &fl!("prefs-albums-chronological-sort", "descending"),
        ]);
        album_sort_row.set_model(Some(&list));

        let model = Self {
            settings_state: settings_state.clone(),
            parent,
            dialog: dialog.clone(),
            settings: settings_state.read().clone(),
            album_sort: album_sort_row.clone(),
            min_face_px_row: min_face_px_row.clone(),
            preview_format_row: preview_format_row.clone(),
        };

        let widgets = view_output!();

        sender.input(PreferencesInput::SettingsChanged(model.settings.clone()));

        AsyncComponentParts { model, widgets }
    }

    async fn update(&mut self, msg: Self::Input, sender: AsyncComponentSender<Self>) {
        match msg {
            PreferencesInput::Present => {
                self.settings = self.settings_state.read().clone();
                self.dialog.present(Some(&self.parent));
            }
            PreferencesInput::SettingsChanged(settings) => {
                info!("Received update from settings shared state");
                self.settings = settings;

                let index = match self.settings.album_sort {
                    AlbumSort::Ascending => 0,
                    AlbumSort::Descending => 1,
                };

                self.album_sort.set_selected(index);

                let min_face_px_index = match self.settings.min_face_px {
                    24 => 0,
                    32 => 1,
                    64 => 3,
                    _ => 2,
                };
                self.min_face_px_row.set_selected(min_face_px_index);

                let preview_format_index = match self.settings.preview_format {
                    ThumbnailFormat::Png => 1,
                    ThumbnailFormat::Jpeg => 0,
                };
                self.preview_format_row.set_selected(preview_format_index);
            }
            PreferencesInput::UpdateShowSelfies(show_selfies) => {
                info!("Update show selfies: {}", show_selfies);
                self.settings.show_selfies = show_selfies;
                *self.settings_state.write() = self.settings.clone();
            }
            PreferencesInput::UpdateFaceRecognitionAuto(enable) => {
                info!("Update auto face recognition: {:?}", enable);
                self.settings.face_recognition_auto = enable;
                *self.settings_state.write() = self.settings.clone();
            }
            PreferencesInput::UpdateXmpFaceTags(enable) => {
                info!("Update XMP face tags: {:?}", enable);
                self.settings.xmp_face_tags = enable;
                *self.settings_state.write() = self.settings.clone();
                if enable {
                    let _ = sender.output(PreferencesOutput::XmpFaceTagsEnabled);
                }
            }
            PreferencesInput::UpdateWriteFaceTags(enable) => {
                info!("Update write face tags: {:?}", enable);
                self.settings.write_face_tags = enable;
                *self.settings_state.write() = self.settings.clone();
            }
            PreferencesInput::UpdateProcessMotionPhotos(enable) => {
                info!("Update process motion photos: {:?}", enable);
                self.settings.process_motion_photos = enable;
                *self.settings_state.write() = self.settings.clone();
                if enable {
                    let _ = sender.output(PreferencesOutput::ProcessMotionPhotos);
                }
            }
            PreferencesInput::UpdateFaceDetectionMode(mode) => {
                info!("Update face detection mode: {:?}", mode);
                self.settings.face_detection_mode = mode;
                *self.settings_state.write() = self.settings.clone();
                if mode == FaceDetectionMode::On {
                    let _ = sender.output(PreferencesOutput::EnableFaceDetection);
                }
            }
            PreferencesInput::UpdateFaceDetectionFallback(enable) => {
                info!("Update BlazeFace+MTCNN fallback: {:?}", enable);
                self.settings.face_detection_fallback = enable;
                *self.settings_state.write() = self.settings.clone();
                // Enabling queues a scan. The primary YuNet pass finds no new
                // work, so only the idle fallback pass runs. Disabling keeps
                // already-detected fallback faces and stops future passes.
                if enable {
                    let _ = sender.output(PreferencesOutput::EnableFaceDetection);
                }
            }
            PreferencesInput::UpdateMinFacePx(min_face_px) => {
                info!("Update minimum face size: {} px", min_face_px);
                self.settings.min_face_px = min_face_px;
                *self.settings_state.write() = self.settings.clone();
            }
            PreferencesInput::UpdatePreviewFormat(format) => {
                info!("Update preview format: {:?}", format);
                self.settings.preview_format = format;
                fotema_core::thumbnailify::set_format(format);
                *self.settings_state.write() = self.settings.clone();
            }
            PreferencesInput::Sort(mode) => {
                info!("Update album sort: {:?}", mode);
                self.settings.album_sort = mode;
                *self.settings_state.write() = self.settings.clone();
            }
            PreferencesInput::ChoosePicturesDir => {
                info!("Presenting select pictures directory file chooser");
                if let Some(root) = gtk::Widget::root(self.parent.widget_ref()) {
                    let identifier = WindowIdentifier::from_native(&root).await;
                    let request = OpenFileRequest::default()
                        .directory(true)
                        .identifier(identifier)
                        .modal(true) // can't be modal without identifier.
                        .multiple(false);

                    match request.send().await.and_then(|r| r.response()) {
                        Ok(files) => {
                            info!("Open: {:?}", files);
                            if let Some(first) = files.uris().first() {
                                let some_library_base_dir =
                                    glib::Uri::parse(first.as_str(), glib::UriFlags::NONE)
                                        .map(|glib_uri| PathBuf::from(glib_uri.path()))
                                        .ok();

                                if let Some(library_base_dir) = some_library_base_dir {
                                    info!(
                                        "User has chosen picture library at: {:?}",
                                        library_base_dir
                                    );
                                    if self.settings.library_base_dir.sandbox_path
                                        != library_base_dir
                                    {
                                        info!(
                                            "New pictures base director is: {:?}",
                                            library_base_dir
                                        );
                                        self.settings.library_base_dir =
                                            host_path::host_path(&library_base_dir)
                                                .await
                                                .unwrap_or(FlatpakPathBuf::build(
                                                    &library_base_dir,
                                                    &library_base_dir,
                                                ));
                                        *self.settings_state.write() = self.settings.clone();
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            error!("Failed to open a file: {err}");
                        }
                    }
                }
            }
        }
    }
}
