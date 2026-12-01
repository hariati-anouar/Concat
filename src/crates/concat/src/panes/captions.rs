// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Jareer Abdullah and Concat contributors

//! The captions sheet: the tray's Captions tool, as a form and then as a
//! progress report.
//!
//! One switch says what it captions: "Use Sample Voice", on, takes
//! the words from a clip with sound, chosen in the sheet from the clips on
//! the timeline that have any; off, from a script typed in it. It opens on
//! when a clip with sound is selected, or when a clip's menu opened it on
//! that clip, and off otherwise. Either lands as one batch of title clips,
//! one undo step.
//! The transcriber runs on a worker and reports as
//! [`CaptionsMsg::Progress`], ending as [`CaptionsMsg::Finished`].
//!
//! The sheet also reads a SubRip file in as captions, with the same look,
//! and writes the timeline's captions out as one.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use concat_core::Halt;
use concat_doc::commands::{Command, Cue};
use concat_doc::model::{Content, Item, LaneId, TimeMap, Title};
use concat_host::captions::{CAPTION_OFFSETS, CAPTION_SIZES, place_captions};

use crate::doc_view::{self, Kind};
use crate::srt;
use concat_speech::JobStage;
use concat_speech::transcribe::Segment;

use crate::host::{on_ui_in_project, spawn_long_in_project};
use crate::i18n::{t, tf};
use crate::panes::Msg;
use crate::panes::pace::{Pace, Stage, Timings};
use crate::panes::settings::installed;
use crate::studio::Studio;
use crate::ui::CaptionsSheetData;

/// A rough speaking rate, for a script's timing and the speech sheet's
/// estimate.
pub const CHARS_PER_SECOND: f32 = 14.0;

/// Everything that can happen to the captions sheet.
#[derive(Clone, Debug)]
pub enum CaptionsMsg {
    /// The tray's Captions tool: the selected clip's voice when it has
    /// sound, the script otherwise.
    Open,
    /// A clip's menu: the sheet on that clip's voice.
    OpenOnClip(String),
    Close,
    /// The library's Captions page came into view, or left it: a desk's
    /// home for what the phone's sheet shows.
    Shown(bool),
    /// The "Use Sample Voice" switch.
    VoiceToggled(bool),
    /// Row in the list of clips with sound.
    SourceChanged(i32),
    TextEdited(String),
    ModelChanged(i32),
    /// Row in the language list: 0 is "Auto-detect", then
    /// [`concat_speech::transcribe::LANGUAGES`] in its order.
    LanguageChanged(i32),
    MinimumWordsChanged(i32),
    MaximumWordsChanged(i32),
    PlacementChanged(i32),
    SizeChanged(i32),
    /// Run the pass the sheet describes.
    Begin,
    Cancel,
    /// The transcriber's worker reporting the stage it is in.
    Progress(JobStage),
    /// The transcriber's worker is done: what was said, or why not.
    Finished(Result<Vec<Segment>, Halt>),
    /// Asks for a SubRip file to read in.
    ImportSrt,
    /// The SubRip file chosen: its cues as captions.
    ImportSrtFrom(PathBuf),
    /// Asks where to write the captions as SubRip.
    ExportSrt,
    /// Where they go.
    ExportSrtTo(PathBuf),
}

/// How the timestamps Whisper returns map back onto the timeline.
#[derive(Clone, Debug)]
enum CaptionTiming {
    /// A joined chain has one constant rate across all its split pieces.
    Constant { start: f64, speed: f64 },
    /// A single clip may have a keyed speed curve, or play in reverse.
    SourceMap {
        clip: Box<Item>,
        source_start: f64,
        window: f64,
        reverse: bool,
    },
}

impl CaptionTiming {
    /// Where this transcription's clip starts on the timeline, for logs.
    fn timeline_start(&self) -> f64 {
        match self {
            Self::Constant { start, .. } => *start,
            Self::SourceMap { clip, .. } => doc_view::start_s(clip.as_ref()),
        }
    }
}

/// The clip a transcription is running over, as the finished segments need it.
#[derive(Clone, Debug)]
struct Subject {
    timing: CaptionTiming,
    /// The look chosen when the run began.
    look: (f64, f64),
    /// The transcriber model, and the thirty-second windows whisper reads
    /// the sound in: what the run's timing is kept by.
    model: String,
    windows: f32,
}

/// A Whisper segment placed at its real timeline time, including keyed speed
/// curves. Whisper timestamps are relative to the decoded source samples.
fn caption_cue(segment: Segment, timing: &CaptionTiming) -> Option<Cue> {
    let (start, len) = match timing {
        CaptionTiming::Constant { start, speed } => (
            doc_view::tick(*start + segment.start / *speed),
            doc_view::len(((segment.end - segment.start) / *speed).max(0.2)),
        ),
        CaptionTiming::SourceMap {
            clip,
            source_start,
            window,
            reverse,
        } => {
            let source_at = |elapsed: f64| {
                let source = if *reverse {
                    *source_start + *window - elapsed
                } else {
                    *source_start + elapsed
                };
                doc_view::tick(source)
            };
            let start = doc_view::timeline_at_source(clip.as_ref(), source_at(segment.start))?;
            let end = doc_view::timeline_at_source(clip.as_ref(), source_at(segment.end))?;
            let duration = doc_view::dur_secs(end - start);
            if duration <= 0.0 {
                return None;
            }
            (start, doc_view::len(duration.max(0.2)))
        }
    };
    Some(Cue {
        start,
        len,
        words: segment.text.trim().to_owned(),
    })
}

/// Seconds whisper takes over one thirty-second window, per megabyte of
/// model, before a run on the model has been timed: about a second for
/// base and ten for medium on eight cores of a recent CPU.
const WINDOW_SECONDS_PER_MB: f32 = 1.0 / 160.0;

/// The captions sheet's state.
#[derive(Default)]
pub struct CaptionsPane {
    /// The sheet is up: a phone's, or a window too narrow for the library.
    pub open: bool,
    /// The library's Captions page is up, on a desk.
    pub shown: bool,
    /// "Use Sample Voice": the words come from [`Self::clip`]'s sound
    /// when on, from [`Self::text`] when off.
    pub from_voice: bool,
    /// The clip whose voice is transcribed: one with sound, chosen from the
    /// timeline's. Kept while the switch is off, so turning it back on
    /// returns to the same clip. The panel floats over a live editor, so
    /// a clip with sound selected since is the one shown and run instead;
    /// see [`Self::subject_clip`].
    pub clip: Option<String>,
    /// The sole selection when [`Self::clip`] was chosen - opened on, or
    /// picked from the list - so a later selection can be told from it.
    chosen_with: Option<String>,
    /// The script's words.
    pub text: String,
    /// Row in the installed transcriber list.
    pub model: usize,
    /// The language the voice speaks, by whisper's code; `None` is
    /// whisper's to hear. Remembered across runs as
    /// `Preferences::caption_language`, so a person who captions in
    /// Indonesian says so once. An English-only model ignores it.
    pub language: Option<String>,
    /// Preferred lower and upper word counts for generated speech captions.
    pub min_words: usize,
    pub max_words: usize,
    /// 0 bottom, 1 centre, 2 top.
    pub placement: usize,
    /// 0 small, 1 medium, 2 large.
    pub size: usize,
    pub running: bool,
    /// How far the running transcription looks.
    pub pace: Pace,
    /// Why the last run failed, when it did.
    pub message: String,
    /// The clip under the running transcription.
    subject: Option<Subject>,
    /// How long each model took this session, for the next run's bar.
    timings: Timings,
    /// What the style picker's search holds.
    pub style_query: String,
}

impl CaptionsPane {
    /// Applies one message. The studio is the rest of the window; while
    /// this runs the studio's copy of the pane is a blank it must not read.
    pub fn update(&mut self, msg: CaptionsMsg, studio: &mut Studio) {
        match msg {
            // A run in progress is shown as it is, however the panel is
            // asked for again: closing it never stopped the run.
            CaptionsMsg::Open | CaptionsMsg::OpenOnClip(_) if self.running => {
                self.open = true;
                self.show_in_library(studio);
            }
            CaptionsMsg::Open => {
                let selected = studio.sole_selection();
                self.open_on(studio, selected, false);
                self.show_in_library(studio);
            }
            CaptionsMsg::OpenOnClip(id) => {
                self.open_on(studio, Some(id), true);
                self.show_in_library(studio);
            }
            CaptionsMsg::Close => self.open = false,
            CaptionsMsg::Shown(shown) => {
                // First shown with nothing asked for yet: the panel as the
                // tray's button would set it up, without the sheet.
                if shown
                    && !self.shown
                    && !self.open
                    && !self.running
                    && self.clip.is_none()
                    && self.text.is_empty()
                {
                    let selected = studio.sole_selection();
                    self.open_on(studio, selected, false);
                    self.open = false;
                }
                self.shown = shown;
            }
            CaptionsMsg::VoiceToggled(on) => {
                self.from_voice = on;
                self.message.clear();
                let sources = sources(studio);
                if on
                    && !self
                        .clip
                        .as_ref()
                        .is_some_and(|id| sources.iter().any(|s| &s.id == id))
                {
                    self.clip = sources.first().map(|source| source.id.clone());
                    self.chosen_with = studio.sole_selection();
                }
            }
            CaptionsMsg::SourceChanged(index) => {
                if let Some(source) = usize::try_from(index)
                    .ok()
                    .and_then(|index| sources(studio).into_iter().nth(index))
                {
                    self.clip = Some(source.id);
                    self.chosen_with = studio.sole_selection();
                    self.message.clear();
                }
            }
            CaptionsMsg::TextEdited(text) => self.text = text,
            CaptionsMsg::ModelChanged(index) => self.model = index.max(0) as usize,
            CaptionsMsg::LanguageChanged(index) => {
                self.language = language_at(index);
                studio.prefs.caption_language = self.language.clone();
                studio.prefs.save(&studio.host.dirs);
            }
            CaptionsMsg::MinimumWordsChanged(index) => {
                self.min_words = word_count_at(index);
                self.max_words = self.max_words.max(self.min_words).min(MAX_CAPTION_WORDS);
                self.save_word_range(studio);
            }
            CaptionsMsg::MaximumWordsChanged(index) => {
                self.max_words = word_count_at(index).max(self.min_words);
                self.save_word_range(studio);
            }
            CaptionsMsg::PlacementChanged(index) => {
                self.placement = (index.max(0) as usize).min(2);
            }
            CaptionsMsg::SizeChanged(index) => self.size = (index.max(0) as usize).min(2),
            CaptionsMsg::Begin => {
                if self.from_voice {
                    self.run_sound(studio);
                } else {
                    self.run_script(studio);
                }
            }
            CaptionsMsg::Cancel => {
                studio.host.transcriber.cancel();
                self.running = false;
                self.open = false;
            }
            CaptionsMsg::Progress(stage) => self.pace.report(stage),
            CaptionsMsg::Finished(result) => {
                self.running = false;
                let subject = self.subject.take();
                if let (Ok(_), Some(subject)) = (&result, &subject) {
                    self.timings
                        .keep(&subject.model, self.pace.learned(subject.windows));
                }
                match result {
                    Ok(segments) => {
                        let segments =
                            word_range_segments(segments, self.min_words, self.max_words);
                        let Some(subject) = subject else {
                            return;
                        };
                        let look = subject.look;
                        let (base, font) = caption_base(studio);
                        let cues: Vec<Cue> = segments
                            .into_iter()
                            .filter(|segment| !segment.text.trim().is_empty())
                            .filter_map(|segment| caption_cue(segment, &subject.timing))
                            .collect();
                        let count = cues.len();
                        let commands: Vec<Command> = place_captions(cues, look, base.as_ref())
                            .into_iter()
                            .collect();
                        self.open = false;
                        if count == 0 {
                            log::info!("captions: placed none · nothing was said in the clip");
                            studio.notify(&t("captions.nothingSaidClip"), true);
                        } else {
                            log::info!(
                                "captions: placed {count} captions from {:.2} s",
                                subject.timing.timeline_start()
                            );
                            let _told = crate::studio::Asked::told();
                            studio.apply(Command::Batch {
                                commands: font.into_iter().chain(commands).collect(),
                            });
                            studio.notify(&tf("captions.addedCaptions", &[&count]), false);
                        }
                    }
                    // Asked for: the sheet is already on its way down.
                    Err(Halt::Cancelled) => self.open = false,
                    // Closed while it ran: the panel is not there to say
                    // it, so the notice does, and the panel too next time.
                    Err(Halt::Failed(error)) => {
                        if !self.open {
                            studio.notify(&error, true);
                        }
                        self.message = error;
                    }
                }
            }
            // Asked with the studio unborrowed, on a turn of its own; see
            // `host::after_dialog`.
            CaptionsMsg::ImportSrt => crate::host::pick_files_then(
                t("captions.importSrt"),
                Some((t("captions.subRipSubtitles"), &["srt"])),
                |studio, _, _, paths| {
                    if let Some(path) = paths.into_iter().next() {
                        studio.handle(Msg::Captions(CaptionsMsg::ImportSrtFrom(path)));
                    }
                },
            ),
            CaptionsMsg::ImportSrtFrom(path) => self.import_srt(studio, &path),
            CaptionsMsg::ExportSrt => self.ask_export_srt(studio),
            CaptionsMsg::ExportSrtTo(path) => self.export_srt(studio, &path),
        }
    }

    /// A SubRip file's cues as captions where the file times them, with
    /// the sheet's look: one batch, one undo step. A file that is not
    /// UTF-8 is read as best it can be.
    fn import_srt(&mut self, studio: &mut Studio, path: &Path) {
        let cues = std::fs::read(path)
            .map_err(|error| error.to_string())
            .map(|bytes| srt::parse(&String::from_utf8_lossy(&bytes)));
        let cues = match cues {
            Ok(cues) => cues,
            Err(error) => {
                log::warn!(
                    "captions: reading the subtitles in {} failed: {error}; no captions were placed",
                    crate::studio::file_name_of(&path.to_string_lossy())
                );
                self.message = tf("captions.couldNotReadSubtitles", &[&error]);
                return;
            }
        };
        let look = self.look();
        let (base, font) = caption_base(studio);
        let count = cues
            .iter()
            .filter(|cue| !cue.text.trim().is_empty())
            .count();
        let commands = srt_commands(cues, look, base.as_ref());
        if commands.is_empty() {
            self.message = t("captions.noSubtitlesInFile");
            return;
        }
        self.open = false;
        log::info!(
            "captions: placed {count} captions from the subtitles in {}",
            crate::studio::file_name_of(&path.to_string_lossy())
        );
        let _told = crate::studio::Asked::told();
        studio.apply(Command::Batch {
            commands: font.into_iter().chain(commands).collect(),
        });
        studio.notify(&tf("captions.addedCaptions", &[&count]), false);
    }

    /// Asks where to write the captions, offering the project's folder
    /// and its name. A phone has no such dialog: the file is written
    /// beside the project under a name nothing there has, and handed to
    /// the phone to put where its file manager shows it.
    fn ask_export_srt(&mut self, studio: &mut Studio) {
        if export_lane(studio).is_none() {
            self.message = t("captions.noCaptionsToExport");
            return;
        }
        let name = format!("{}.srt", file_stem(studio));
        // No project, no project folder: Documents, as anywhere else a
        // file is written with nothing better to offer.
        let folder = studio
            .session
            .as_ref()
            .map(|session| PathBuf::from(session.path()))
            .unwrap_or_else(|| PathBuf::from(crate::studio::home_folder("Documents")));
        let title = t("captions.exportSrt");
        let family = t("captions.subRipSubtitles");
        crate::host::after_dialog(
            move || {
                let chosen = crate::platform::save_file(
                    &title,
                    &folder,
                    &name,
                    (family.as_str(), &["srt"]),
                )?;
                Some(
                    if chosen
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("srt"))
                    {
                        chosen
                    } else {
                        chosen.with_extension("srt")
                    },
                )
            },
            |studio, _, _, path| studio.handle(Msg::Captions(CaptionsMsg::ExportSrtTo(path))),
        );
    }

    /// Writes the captions to `path` as SubRip, and says how many and
    /// where.
    fn export_srt(&mut self, studio: &mut Studio, path: &Path) {
        let Some(lane) = export_lane(studio) else {
            self.message = t("captions.noCaptionsToExport");
            return;
        };
        let cues = srt::title_cues(studio.doc(), Some(lane.lane));
        if let Err(error) = std::fs::write(path, srt::write(&cues)) {
            log::warn!(
                "captions: writing the subtitles to {} failed: {error}; nothing was exported",
                crate::studio::file_name_of(&path.to_string_lossy())
            );
            self.message = tf("captions.couldNotWriteSubtitles", &[&error]);
            return;
        }
        log::info!(
            "captions: exported {} captions to {}",
            cues.len(),
            crate::studio::file_name_of(&path.to_string_lossy())
        );
        self.open = false;
        let count = cues.len();
        // Which lane was written goes without saying when it was the
        // selected title's, or the only lane with titles; otherwise the
        // notice says it was the busiest, and how to pick another.
        let busiest = lane.busiest && srt::title_lanes(studio.doc()) > 1;
        // Each key spelled out where it is used: scripts/locales.py finds
        // the strings the source asks for by reading it.
        let place = path.display().to_string();
        let said = if busiest {
            tf("captions.exportedBusiestLane", &[&count, &place])
        } else {
            tf("captions.exportedCaptions", &[&count, &place])
        };
        studio.notify(&said, false);
    }

    /// The sheet opened afresh. `clip` is the clip it was opened on, if
    /// any: the switch starts on when that clip has sound, or when a clip's
    /// menu asked for its voice (`voice`), in which case a clip without
    /// sound falls to the first clip that has some.
    /// On a desk the panel is the library's Captions page, not a sheet:
    /// the library is put in the dock if it was taken out, and turned to
    /// that page. A phone, or a window too narrow for the library beside
    /// the work, keeps the sheet.
    fn show_in_library(&mut self, studio: &mut Studio) {
        if studio.meters.phone || studio.compact {
            return;
        }
        self.open = false;
        if !studio.dock.contains(crate::ui::PaneKind::Media) {
            crate::add_pane(studio, crate::ui::PaneKind::Media);
            studio.remember_layout_soon();
        }
        studio.captions_jump += 1;
    }

    fn open_on(&mut self, studio: &Studio, clip: Option<String>, voice: bool) {
        let installed = installed(&studio.settings.transcribers);
        let model = installed.iter().position(|model| model.active).unwrap_or(0);
        let sources = sources(studio);
        let sounding = clip.filter(|id| sources.iter().any(|source| &source.id == id));
        let from_voice = voice || sounding.is_some();
        let clip = sounding.or_else(|| {
            from_voice
                .then(|| sources.first().map(|source| source.id.clone()))
                .flatten()
        });
        let min_words = studio
            .prefs
            .caption_min_words
            .unwrap_or(2)
            .clamp(1, MAX_CAPTION_WORDS as u8) as usize;
        let max_words = (studio
            .prefs
            .caption_max_words
            .unwrap_or(4)
            .clamp(1, MAX_CAPTION_WORDS as u8) as usize)
            .max(min_words);
        *self = CaptionsPane {
            open: true,
            from_voice,
            clip,
            chosen_with: studio.sole_selection(),
            model,
            // A code the list no longer has is heard instead.
            language: studio
                .prefs
                .caption_language
                .clone()
                .filter(|code| language_row(Some(code)) > 0),
            placement: 0,
            size: 1,
            min_words,
            max_words,
            timings: std::mem::take(&mut self.timings),
            shown: self.shown,
            ..CaptionsPane::default()
        };
    }

    /// The clip the panel transcribes, and the one its list shows - the
    /// same answer for both, so it never runs a clip it is not showing.
    /// The editor stays live under the panel: a clip with sound selected
    /// since the panel's clip was chosen is the one meant now, and is
    /// taken. Otherwise the chosen clip while it is still on the timeline
    /// with sound, and none - nothing to run - when it is not.
    fn subject_clip(&self, studio: &Studio, sources: &[Source]) -> Option<String> {
        follow_selection(
            studio.sole_selection(),
            self.chosen_with.as_deref(),
            self.clip.as_deref(),
            |id| sources.iter().any(|source| source.id == id),
        )
    }

    /// A caption's look, by the sheet's rows: where it sits and its size.
    fn look(&self) -> (f64, f64) {
        (
            CAPTION_OFFSETS[self.placement.min(2)],
            CAPTION_SIZES[self.size.min(2)],
        )
    }

    /// Saves the selected speech-caption word range in one preference update.
    fn save_word_range(&self, studio: &mut Studio) {
        studio.prefs.caption_min_words = Some(self.min_words.clamp(1, MAX_CAPTION_WORDS) as u8);
        studio.prefs.caption_max_words = Some(
            self.max_words
                .max(self.min_words)
                .clamp(1, MAX_CAPTION_WORDS) as u8,
        );
        studio.prefs.save(&studio.host.dirs);
    }

    /// The script as titles, one after another from the playhead.
    fn run_script(&mut self, studio: &mut Studio) {
        let lines = script_captions(&self.text);
        if lines.is_empty() {
            self.message = t("captions.nothingToCaptionYet");
            return;
        }
        let look = self.look();
        let mut at = f64::from(studio.playhead);
        let (base, font) = caption_base(studio);
        let cues: Vec<Cue> = lines
            .into_iter()
            .map(|(text, seconds)| {
                let cue = Cue {
                    start: doc_view::tick(at),
                    len: doc_view::len(seconds),
                    words: text,
                };
                at += seconds;
                cue
            })
            .collect();
        let count = cues.len();
        let commands: Vec<Command> = place_captions(cues, look, base.as_ref())
            .into_iter()
            .collect();
        self.open = false;
        log::info!(
            "captions: placed {count} captions from a script, from {:.2} s",
            studio.playhead
        );
        let _told = crate::studio::Asked::told();
        studio.apply(Command::Batch {
            commands: font.into_iter().chain(commands).collect(),
        });
        studio.notify(&tf("captions.addedCaptions", &[&count]), false);
    }

    /// The sheet's clip through the transcriber on a worker, reporting into
    /// the sheet as it goes.
    fn run_sound(&mut self, studio: &mut Studio) {
        // The clip the panel shows, and no other: see `subject_clip`.
        let Some(clip_id) = self.subject_clip(studio, &sources(studio)) else {
            self.message = t("captions.clipNoLongerTimeline");
            return;
        };
        let Some(clip) = studio.clip(&clip_id).cloned() else {
            self.message = t("captions.clipNoLongerTimeline");
            return;
        };

        // A split leaves adjacent pieces of one source on the same lane.
        // Read the full uninterrupted chain so Whisper does not restart at
        // every edit. Keyed speed curves stay on the single-item path.
        let chain = caption_source_chain(studio.committed(), &clip_id, &clip);
        // Whisper reads source audio forwards. For a clip that plays in
        // reverse, decode its covered source interval from the low end and
        // reverse the samples before transcription; the returned times then
        // still increase from the clip's timeline start.
        let source_speed = doc_view::speed(&clip);
        let reverse = source_speed < 0.0;
        let speed = source_speed.abs();
        let (caption_start, caption_source_start, window) = if chain.len() > 1 {
            let first = chain[0];
            let window = chain
                .iter()
                .filter_map(|piece| doc_view::covered(piece))
                .map(|(_, span)| doc_view::dur_secs(span).abs())
                .sum::<f64>();
            (
                doc_view::start_s(first),
                doc_view::in_point_s(first),
                window,
            )
        } else {
            let (source_start, window) = doc_view::covered(&clip).map_or_else(
                || (doc_view::in_point_s(&clip), doc_view::len_s(&clip) * speed),
                |(from, span)| {
                    let start = if reverse { from + span } else { from };
                    (doc_view::secs(start), doc_view::dur_secs(span).abs())
                },
            );
            (doc_view::start_s(&clip), source_start, window)
        };
        let timing = if chain.len() > 1 || doc_view::covered(&clip).is_none() {
            CaptionTiming::Constant {
                start: caption_start,
                speed,
            }
        } else {
            CaptionTiming::SourceMap {
                clip: Box::new(clip.clone()),
                source_start: caption_source_start,
                window,
                reverse,
            }
        };
        let Some(media) = doc_view::media_of(studio.committed(), &clip).cloned() else {
            self.message = t("captions.clipHasNoFile");
            return;
        };
        let stream = match &clip.content {
            concat_doc::model::Content::Media(cut) => cut.stream,
            _ => None,
        };
        let Some((model, megabytes)) = installed(&studio.settings.transcribers)
            .get(self.model)
            .map(|model| (model.id.clone(), model.megabytes))
        else {
            self.message = t("captions.downloadTranscriberModelFirst");
            return;
        };
        let request = concat_speech::transcribe::TranscribeRequest {
            path: media.path.clone(),
            audio_stream: stream,
            source_start: caption_source_start,
            window,
            reverse,
            model_id: model.clone(),
            language: (!concat_speech::transcribe::english_only(&model))
                .then(|| self.language.clone())
                .flatten(),
        };
        let dirs = studio.host.dirs.clone();
        let transcriber = Arc::clone(&studio.host.transcriber);
        // The run as the bar lays it out: the sound read in at a few
        // hundred times its length, the model loaded unless it still is,
        // and whisper a window at a time - at the pace the last run on
        // this model measured, or the estimate by its size.
        let windows = (request.window / 30.0).ceil().max(1.0) as f32;
        let learned = self.timings.get(&model);
        let loaded = studio.host.transcriber.loaded_model().as_deref() == Some(model.as_str());
        let load = if loaded {
            0.0
        } else {
            learned.load.unwrap_or(0.5 + megabytes / 400.0)
        };
        let per_window = learned
            .per_unit
            .unwrap_or(0.3 + megabytes * WINDOW_SECONDS_PER_MB);
        self.pace = Pace::new(vec![
            (Stage::Reading, 0.2 + request.window as f32 / 400.0),
            (Stage::Loading, load),
            (Stage::Working, windows * per_window),
        ]);
        self.subject = Some(Subject {
            timing,
            look: self.look(),
            model,
            windows,
        });
        self.running = true;
        self.message.clear();
        let epoch = crate::host::project_epoch();
        spawn_long_in_project(
            move || {
                let report = move |stage: JobStage| {
                    on_ui_in_project(epoch, move |studio, _, _| {
                        studio.handle(Msg::Captions(CaptionsMsg::Progress(stage)));
                    });
                };
                // In a process of its own where the machine can start one:
                // whisper failing there costs the captions one run and never
                // the editor (#673, #736, #715). CONCAT_TRANSCRIBE_IN_PROCESS
                // keeps it here.
                if std::env::var_os("CONCAT_TRANSCRIBE_IN_PROCESS").is_none()
                    && let Ok(program) = std::env::current_exe()
                    && let Some(heard) =
                        concat_speech::apart::transcribe(&program, &dirs, &request, report)
                {
                    return heard;
                }
                transcriber.transcribe(&dirs, &request, report)
            },
            |studio, _, _, result| studio.handle(Msg::Captions(CaptionsMsg::Finished(result))),
        );
    }

    /// Whether the model the sheet has chosen hears only English.
    fn english_only(&self, studio: &Studio) -> bool {
        installed(&studio.settings.transcribers)
            .get(self.model)
            .is_some_and(|model| concat_speech::transcribe::english_only(&model.id))
    }

    /// The sheet's language list: "Auto-detect", then every language
    /// whisper knows by its own name. An English-only model hears English
    /// and nothing else, so its list is English alone, and is not a choice.
    /// Empty while the sheet is closed, which is most of the time.
    pub fn language_rows(&self, studio: &Studio) -> Vec<slint::SharedString> {
        if !self.open && !self.shown {
            return Vec::new();
        }
        if self.english_only(studio) {
            return vec![ENGLISH.into()];
        }
        std::iter::once(t("captions.autoDetect").into())
            .chain(
                concat_speech::transcribe::LANGUAGES
                    .iter()
                    .map(|(_, name)| (*name).into()),
            )
            .collect()
    }

    /// The sheet as Slint shows it.
    pub fn data(&self, studio: &Studio) -> CaptionsSheetData {
        let sources = if self.open || self.shown {
            sources(studio)
        } else {
            Vec::new()
        };
        let source = self
            .subject_clip(studio, &sources)
            .and_then(|id| sources.iter().position(|source| source.id == id))
            .map_or(-1, |index| index as i32);
        let labels: Vec<slint::SharedString> = sources
            .into_iter()
            .map(|source| source.label.into())
            .collect();
        let english_only = self.english_only(studio);
        CaptionsSheetData {
            open: self.open,
            from_voice: self.from_voice,
            sources: std::rc::Rc::new(slint::VecModel::from(labels)).into(),
            source,
            text: self.text.as_str().into(),
            model: self.model as i32,
            language: if english_only {
                0
            } else {
                language_row(self.language.as_deref()) as i32
            },
            language_fixed: english_only,
            placement: self.placement as i32,
            size: self.size as i32,
            min_words: self.min_words.clamp(1, MAX_CAPTION_WORDS) as i32,
            max_words: self.max_words.clamp(
                self.min_words.clamp(1, MAX_CAPTION_WORDS),
                MAX_CAPTION_WORDS,
            ) as i32,
            running: self.running,
            progress: self.pace.floor,
            ceiling: self.pace.ceiling,
            step: self.pace.step,
            left: self.pace.left,
            stage: match self.pace.stage() {
                Some(Stage::Loading) => t("captions.loadingTheModel"),
                Some(Stage::Working) => t("captions.transcribing"),
                _ => t("captions.readingTheSound"),
            }
            .into(),
            ready: !installed(&studio.settings.transcribers).is_empty(),
            message: self.message.as_str().into(),
        }
    }
}

/// Maximum word count exposed by the speech-caption controls.
const MAX_CAPTION_WORDS: usize = 12;

/// Maps a zero-based Select row to its one-based word count.
fn word_count_at(index: i32) -> usize {
    usize::try_from(index)
        .unwrap_or(0)
        .saturating_add(1)
        .clamp(1, MAX_CAPTION_WORDS)
}

/// Splits Whisper phrases into captions within the requested word range
/// where possible. Whisper timestamps whole phrases, so split times are
/// estimated from each group's share of the phrase's character count.
fn word_range_segments(segments: Vec<Segment>, min_words: usize, max_words: usize) -> Vec<Segment> {
    const MAX_MERGE_GAP: f64 = 0.6;

    let min_words = min_words.clamp(1, MAX_CAPTION_WORDS);
    let max_words = max_words.clamp(min_words, MAX_CAPTION_WORDS);
    let split: Vec<Segment> = segments
        .into_iter()
        .flat_map(|segment| split_segment_words(segment, min_words, max_words))
        .collect();
    let mut output: Vec<Segment> = Vec::with_capacity(split.len());
    let mut index = 0;

    while index < split.len() {
        let mut current = split[index].clone();
        let current_words = current.text.split_whitespace().count();

        // Whisper can leave a short phrase at the edge of a segment. Merge
        // it only across a short pause and only when the maximum permits.
        if current_words < min_words {
            if let Some(next) = split.get(index + 1).filter(|next| {
                next.start - current.end <= MAX_MERGE_GAP
                    && current_words + next.text.split_whitespace().count() <= max_words
            }) {
                current.end = next.end;
                current.text = format!("{} {}", current.text.trim(), next.text.trim());
                index += 1;
            } else if let Some(previous) = output.last_mut().filter(|previous| {
                current.start - previous.end <= MAX_MERGE_GAP
                    && previous.text.split_whitespace().count() + current_words <= max_words
            }) {
                previous.end = current.end;
                previous.text = format!("{} {}", previous.text.trim(), current.text.trim());
                index += 1;
                continue;
            }
        }

        output.push(current);
        index += 1;
    }
    output
}

/// Divides one phrase into near-even word groups, with each group's time
/// estimated by its share of the phrase's character count.
fn split_segment_words(segment: Segment, min_words: usize, max_words: usize) -> Vec<Segment> {
    let words: Vec<&str> = segment.text.split_whitespace().collect();
    if words.is_empty() || words.len() <= max_words {
        return vec![segment];
    }

    let fewest_groups = words.len().div_ceil(max_words);
    let most_groups = (words.len() / min_words).max(1);
    let average = (min_words + max_words) as f64 / 2.0;
    let target_groups = (words.len() as f64 / average).round() as usize;
    let groups = target_groups.clamp(fewest_groups, most_groups.max(fewest_groups));
    let base = words.len() / groups;
    let extra = words.len() % groups;
    let weights: Vec<usize> = words
        .iter()
        .map(|word| word.chars().count().max(1))
        .collect();
    let total_weight: usize = weights.iter().sum();
    let duration = segment.end - segment.start;
    let mut word_at = 0usize;
    let mut consumed_weight = 0usize;
    let mut output = Vec::with_capacity(groups);

    for group_at in 0..groups {
        let count = base + usize::from(group_at < extra);
        let end_word = word_at + count;
        let text = words[word_at..end_word].join(" ");
        let group_weight: usize = weights[word_at..end_word].iter().sum();
        let start = if group_at == 0 {
            segment.start
        } else {
            segment.start + duration * consumed_weight as f64 / total_weight as f64
        };
        consumed_weight += group_weight;
        let end = if group_at + 1 == groups {
            segment.end
        } else {
            segment.start + duration * consumed_weight as f64 / total_weight as f64
        };
        output.push(Segment { start, end, text });
        word_at = end_word;
    }
    output
}

/// English, as the language list names it.
const ENGLISH: &str = "English";

/// The language list's row for `code`: 0, "Auto-detect", for none and
/// for a code the list does not have.
fn language_row(code: Option<&str>) -> usize {
    code.and_then(|code| {
        concat_speech::transcribe::LANGUAGES
            .iter()
            .position(|(known, _)| *known == code)
    })
    .map_or(0, |index| index + 1)
}

/// The language at row `index` of the list; `None` for "Auto-detect" and
/// for a row past its end.
fn language_at(index: i32) -> Option<String> {
    usize::try_from(index)
        .ok()
        .and_then(|row| row.checked_sub(1))
        .and_then(|row| concat_speech::transcribe::LANGUAGES.get(row))
        .map(|(code, _)| (*code).to_owned())
}

/// Imported cues keep the file's timing, including captions shorter than
/// generated speech segments. The title command applies the engine's minimum
/// clip duration where needed.
fn srt_commands(cues: Vec<srt::Cue>, look: (f64, f64), base: Option<&Title>) -> Vec<Command> {
    let cues = cues
        .into_iter()
        .filter(|cue| !cue.text.trim().is_empty())
        .map(|cue| Cue {
            start: cue.start,
            len: (cue.end - cue.start)
                .to_len()
                .unwrap_or(concat_doc::commands::MIN_LEN),
            words: cue.text.trim().to_owned(),
        })
        .collect();
    place_captions(cues, look, base).into_iter().collect()
}

/// The lane an SRT export writes out.
struct ExportLane {
    lane: LaneId,
    /// Chosen as the lane with the most titles, not by a selected title.
    busiest: bool,
}

/// The lane whose titles are written out as captions: the selected
/// title's; or with no title selected, the lane with the most titles -
/// captions come many to a lane, a title card one or two, and nothing
/// else in the document tells them apart (see `srt::busiest_title_lane`).
/// None when the timeline has no title.
fn export_lane(studio: &Studio) -> Option<ExportLane> {
    let selected = studio
        .sole_selection()
        .and_then(|id| studio.clip(&id))
        .filter(|clip| studio.kind(clip) == Kind::Text)
        .map(|clip| clip.lane);
    match selected {
        Some(lane) => Some(ExportLane {
            lane,
            busiest: false,
        }),
        None => srt::busiest_title_lane(studio.doc()).map(|lane| ExportLane {
            lane,
            busiest: true,
        }),
    }
}

/// The name an export is offered under: the project's, as one file name,
/// or "captions" with no project or no usable name.
fn file_stem(studio: &Studio) -> String {
    let name = studio
        .session
        .as_ref()
        .map(|session| session.name().to_owned())
        .unwrap_or_default();
    let stem: String = name
        .trim()
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect();
    let stem = stem.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if stem.is_empty() {
        "captions".to_owned()
    } else {
        stem.to_owned()
    }
}

/// [`CaptionsPane::subject_clip`] with the studio taken out: `selected`
/// the sole selection, `chosen_with` the selection when `clip` was chosen,
/// and `sounds` whether a clip is on the timeline with sound.
fn follow_selection(
    selected: Option<String>,
    chosen_with: Option<&str>,
    clip: Option<&str>,
    sounds: impl Fn(&str) -> bool,
) -> Option<String> {
    if let Some(selected) = selected.filter(|id| sounds(id))
        && Some(selected.as_str()) != chosen_with
    {
        return Some(selected);
    }
    clip.filter(|id| sounds(id)).map(str::to_owned)
}

/// The source and timing of a constant-speed media item, in exact ticks.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CaptionPiece {
    media: String,
    stream: Option<u32>,
    take: String,
    speed_num: i32,
    speed_den: u32,
    timeline_start: i64,
    timeline_end: i64,
    source_start: i64,
    source_end: i64,
}

/// A media item that can safely be part of a single transcription request.
/// Keyed time maps, reverse playback and enhanced copies are excluded.
fn caption_piece(item: &Item) -> Option<CaptionPiece> {
    let Content::Media(cut) = &item.content else {
        return None;
    };
    if cut.enhanced.is_some() {
        return None;
    }
    let TimeMap::Linear { speed, .. } = &cut.time else {
        return None;
    };
    if speed.is_reverse() {
        return None;
    }
    let (source_start, source_span) = doc_view::covered(item)?;
    if source_span.get() <= 0 {
        return None;
    }
    let source_end = source_start.get().checked_add(source_span.get())?;
    Some(CaptionPiece {
        media: format!("{:?}", cut.media),
        stream: cut.stream,
        take: format!("{:?}", cut.take),
        speed_num: speed.num(),
        speed_den: speed.den(),
        timeline_start: item.start.get(),
        timeline_end: item.end()?.get(),
        source_start: source_start.get(),
        source_end,
    })
}

/// Two consecutive pieces touch on the timeline and in the same source run.
fn caption_pieces_touch(left: &CaptionPiece, right: &CaptionPiece) -> bool {
    left.media == right.media
        && left.stream == right.stream
        && left.take == right.take
        && left.speed_num == right.speed_num
        && left.speed_den == right.speed_den
        && left.timeline_end == right.timeline_start
        && left.source_end == right.source_start
}

/// The inclusive part of one lane's ordered item list connected to selected.
fn caption_chain_bounds(pieces: &[Option<CaptionPiece>], selected: usize) -> (usize, usize) {
    if selected >= pieces.len() || pieces[selected].is_none() {
        return (selected, selected);
    }
    let mut first = selected;
    while first > 0 {
        let touches = pieces[first - 1]
            .as_ref()
            .zip(pieces[first].as_ref())
            .is_some_and(|(left, right)| caption_pieces_touch(left, right));
        if !touches {
            break;
        }
        first -= 1;
    }
    let mut last = selected;
    while last + 1 < pieces.len() {
        let touches = pieces[last]
            .as_ref()
            .zip(pieces[last + 1].as_ref())
            .is_some_and(|(left, right)| caption_pieces_touch(left, right));
        if !touches {
            break;
        }
        last += 1;
    }
    (first, last)
}

/// Finds the uninterrupted source chain containing the selected item.
/// Only items on that item's lane are considered, so another use of the
/// same file elsewhere on the timeline is never pulled in.
fn caption_source_chain<'a>(
    doc: &'a concat_doc::model::Model,
    selected_id: &str,
    selected: &'a Item,
) -> Vec<&'a Item> {
    let lane: Vec<_> = doc_view::on_lane(doc, selected.lane).collect();
    let Some(selected_at) = lane
        .iter()
        .position(|(id, _)| id.to_string() == selected_id)
    else {
        return vec![selected];
    };
    let pieces: Vec<Option<CaptionPiece>> =
        lane.iter().map(|(_, item)| caption_piece(item)).collect();
    let (first, last) = caption_chain_bounds(&pieces, selected_at);
    lane[first..=last].iter().map(|(_, item)| *item).collect()
}

/// A clip on the timeline whose voice can be captioned, as the sheet's
/// list shows it.
struct Source {
    id: String,
    label: String,
}

/// The clips on the current timeline that have sound, in the order they
/// play: an audio clip, or a video whose file has an audio stream.
fn sources(studio: &Studio) -> Vec<Source> {
    let doc = studio.doc();
    let mut clips: Vec<_> = doc_view::items(doc)
        .into_iter()
        .filter(|(_, clip)| studio.clip_has_sound(clip))
        .map(|(id, clip)| {
            let name = doc_view::media_of(doc, clip)
                .map_or(clip.name.as_str(), |media| media.name.as_str());
            (clip.start, id, name.to_owned())
        })
        .collect();
    clips.sort_by_key(|(start, id, _)| (*start, *id));
    clips
        .into_iter()
        .map(|(start, id, name)| Source {
            id: id.to_string(),
            label: source_label(&name, doc_view::secs(start)),
        })
        .collect()
}

/// A clip as the list names it: its file and where it starts on the
/// timeline, so two clips of one file are told apart.
fn source_label(name: &str, start: f64) -> String {
    let seconds = start.max(0.0).floor() as u64;
    let (hours, minutes, seconds) = (seconds / 3600, seconds / 60 % 60, seconds % 60);
    if hours > 0 {
        format!("{name} · {hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{name} · {minutes}:{seconds:02}")
    }
}

/// The look captions are set in, before their own size and place: the
/// text preset picked on the sheet (`Preferences::caption_style`), with
/// the font it brings registered on the project in the same undo step;
/// or, for the plain preset or none, the look a title was kept as.
fn caption_base(studio: &Studio) -> (Option<Title>, Option<Command>) {
    let picked = studio
        .prefs
        .caption_style
        .as_deref()
        .filter(|id| *id != "default")
        .and_then(|id| studio.text_presets.iter().find(|preset| preset.id == id));
    match picked {
        Some(preset) => (
            Some(preset.style.clone()),
            crate::presets::install_font(&studio.host.dirs, preset)
                .map(|(family, path)| Command::AddFont { family, path }),
        ),
        None => (
            studio
                .prefs
                .title_look
                .as_ref()
                .map(crate::prefs::TitleLook::to_title),
            None,
        ),
    }
}

/// The preset the sheet shows as picked: the one remembered, while it is
/// still on the list, else the plain one.
pub fn caption_style_id(studio: &Studio) -> &str {
    studio
        .prefs
        .caption_style
        .as_deref()
        .filter(|id| studio.text_presets.iter().any(|preset| preset.id == *id))
        .unwrap_or("default")
}

/// Longest a caption line gets before it is wrapped: about what two lines
/// of broadcast subtitle hold, and what a reader takes in at a glance.
const CAPTION_CHARS: usize = 42;

/// A script as caption lines, each with how long it stays up: a line's
/// reading time at [`CHARS_PER_SECOND`], held to one second at least so
/// a short word is not a flicker, and seven at most so a long line does
/// not hang. A line break in the script is a break the author asked for;
/// within a paragraph a sentence is a caption, and a long sentence wraps
/// at its words.
fn script_captions(text: &str) -> Vec<(String, f64)> {
    text.lines()
        .flat_map(sentences)
        .flat_map(|sentence| wrap_caption(&sentence))
        .map(|line| {
            let seconds =
                (line.chars().count() as f64 / f64::from(CHARS_PER_SECOND)).clamp(1.0, 7.0);
            (line, seconds)
        })
        .collect()
}

/// A paragraph's sentences. A full stop, question or exclamation mark ends
/// one when it is followed by space or by the end - so "3.5" and "e.g." hold
/// together - and the CJK marks end one on their own.
fn sentences(paragraph: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut chars = paragraph.chars().peekable();
    while let Some(ch) = chars.next() {
        current.push(ch);
        let ends = match ch {
            '。' | '！' | '？' => true,
            '.' | '!' | '?' => chars.peek().is_none_or(|next| next.is_whitespace()),
            _ => false,
        };
        if ends {
            let sentence = current.trim();
            if !sentence.is_empty() {
                out.push(sentence.to_owned());
            }
            current.clear();
        }
    }
    let rest = current.trim();
    if !rest.is_empty() {
        out.push(rest.to_owned());
    }
    out
}

/// A sentence in lines of at most [`CAPTION_CHARS`], broken between words;
/// a word longer than a line, or a run of CJK with no spaces, is broken
/// where it must be.
fn wrap_caption(sentence: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    let mut line_chars = 0;
    for word in sentence.split_whitespace() {
        let word_chars = word.chars().count();
        if line_chars > 0 && line_chars + 1 + word_chars > CAPTION_CHARS {
            lines.push(std::mem::take(&mut line));
            line_chars = 0;
        }
        if word_chars > CAPTION_CHARS {
            let mut piece = String::new();
            for ch in word.chars() {
                piece.push(ch);
                if piece.chars().count() == CAPTION_CHARS {
                    lines.push(std::mem::take(&mut piece));
                }
            }
            line = piece;
            line_chars = line.chars().count();
            continue;
        }
        if line_chars > 0 {
            line.push(' ');
            line_chars += 1;
        }
        line.push_str(word);
        line_chars += word_chars;
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::{script_captions, source_label, split_segment_words, word_range_segments};
    use concat_speech::transcribe::Segment;

    /// A long Whisper phrase is split into groups that fit the selected range.
    #[test]
    fn variable_speed_speech_captions_follow_the_source_map() {
        use concat_doc::commands::Command;
        use concat_doc::model::{MediaKind, SpeedPoint};

        let mut bench = crate::doc_view::bench::Bench::new();
        let media = bench.add_media("ramp.wav", MediaKind::Audio, 10.0);
        let id = bench.add_clip(media, bench.main_lane(), 2.0);
        bench.apply(&Command::SetClipSpeedCurve {
            item: id,
            curve: Some(vec![
                SpeedPoint {
                    at: 0.0,
                    speed: 0.5,
                    slope: None,
                },
                SpeedPoint {
                    at: 1.0,
                    speed: 2.0,
                    slope: None,
                },
            ]),
            ripple: false,
        });
        let clip = bench.doc().items.get(id).expect("the clip").clone();
        let map = crate::doc_view::time_map(&clip).expect("the clip's time map");
        let (from, _) = crate::doc_view::covered(&clip).expect("the source window");
        let source_start = crate::doc_view::secs(from);
        let source_at_share = |share| {
            crate::doc_view::source_at(map, crate::doc_view::at_share(&clip, share))
                .expect("source position")
        };
        let quarter = crate::doc_view::at_share(&clip, 0.25);
        let half = crate::doc_view::at_share(&clip, 0.5);
        let segment = Segment {
            start: crate::doc_view::secs(source_at_share(0.25)) - source_start,
            end: crate::doc_view::secs(source_at_share(0.5)) - source_start,
            text: "A phrase".to_owned(),
        };
        let timing = super::CaptionTiming::SourceMap {
            clip: Box::new(clip.as_ref().clone()),
            source_start,
            window: crate::doc_view::dur_secs(
                crate::doc_view::covered(&clip)
                    .expect("the source window")
                    .1,
            ),
            reverse: false,
        };
        let cue = super::caption_cue(segment, &timing).expect("the caption maps to the timeline");
        let expected_start = crate::doc_view::timeline_at(&clip, quarter);
        let expected_end = crate::doc_view::timeline_at(&clip, half);
        assert!(
            (cue.start - expected_start).get().abs() <= 1,
            "caption starts at {:?}, expected {:?}",
            cue.start,
            expected_start
        );
        assert!(
            (crate::doc_view::len_secs(cue.len)
                - crate::doc_view::dur_secs(expected_end - expected_start))
            .abs()
                < 1e-5,
            "caption duration follows the local speed, not the mean"
        );
    }

    #[test]
    fn speech_caption_groups_respect_the_selected_word_range() {
        let split = split_segment_words(
            Segment {
                start: 1.0,
                end: 7.0,
                text: "One two three four five six seven eight nine".into(),
            },
            2,
            4,
        );
        let counts: Vec<usize> = split
            .iter()
            .map(|segment| segment.text.split_whitespace().count())
            .collect();
        assert_eq!(counts, vec![3, 3, 3]);
        assert_eq!(split.first().unwrap().start, 1.0);
        assert_eq!(split.last().unwrap().end, 7.0);
        assert!(
            split
                .windows(2)
                .all(|pair| (pair[0].end - pair[1].start).abs() < 1e-9)
        );
    }

    fn piece(
        media: &str,
        stream: Option<u32>,
        speed_num: i32,
        speed_den: u32,
        timeline_start: i64,
        timeline_end: i64,
        source_start: i64,
        source_end: i64,
    ) -> super::CaptionPiece {
        super::CaptionPiece {
            media: media.to_owned(),
            stream,
            take: "Whole".to_owned(),
            speed_num,
            speed_den,
            timeline_start,
            timeline_end,
            source_start,
            source_end,
        }
    }

    #[test]
    fn split_chain_is_found_from_either_end_and_stops_at_unrelated_use() {
        let pieces = vec![
            Some(piece("media-a", None, 1, 1, 0, 5, 0, 5)),
            Some(piece("media-a", None, 1, 1, 5, 12, 5, 12)),
            Some(piece("media-a", None, 1, 1, 20, 25, 12, 17)),
        ];
        assert_eq!(super::caption_chain_bounds(&pieces, 0), (0, 1));
        assert_eq!(super::caption_chain_bounds(&pieces, 1), (0, 1));
        assert_eq!(super::caption_chain_bounds(&pieces, 2), (2, 2));
    }

    #[test]
    fn split_chain_rejects_media_stream_speed_and_timing_mismatches() {
        let head = piece("media-a", Some(0), 1, 1, 0, 5, 0, 5);
        let same = piece("media-a", Some(0), 1, 1, 5, 10, 5, 10);
        let different_media = piece("media-b", Some(0), 1, 1, 5, 10, 5, 10);
        let different_stream = piece("media-a", Some(1), 1, 1, 5, 10, 5, 10);
        let different_speed = piece("media-a", Some(0), 2, 1, 5, 10, 5, 15);
        let timeline_gap = piece("media-a", Some(0), 1, 1, 6, 11, 5, 10);
        let source_gap = piece("media-a", Some(0), 1, 1, 5, 10, 6, 11);
        for tail in [
            different_media,
            different_stream,
            different_speed,
            timeline_gap,
            source_gap,
        ] {
            assert!(!super::caption_pieces_touch(&head, &tail));
        }
        assert!(super::caption_pieces_touch(&head, &same));
    }

    #[test]
    fn unsupported_speed_curves_break_a_split_chain() {
        let pieces = vec![
            Some(piece("media-a", None, 1, 1, 0, 5, 0, 5)),
            None,
            Some(piece("media-a", None, 1, 1, 5, 10, 5, 10)),
        ];
        assert_eq!(super::caption_chain_bounds(&pieces, 0), (0, 0));
        assert_eq!(super::caption_chain_bounds(&pieces, 2), (2, 2));
    }

    #[test]
    fn short_nearby_phrases_merge_but_long_pauses_do_not() {
        let result = word_range_segments(
            vec![
                Segment {
                    start: 0.0,
                    end: 0.4,
                    text: "Hello".into(),
                },
                Segment {
                    start: 0.5,
                    end: 1.0,
                    text: "there friend".into(),
                },
                Segment {
                    start: 2.0,
                    end: 2.2,
                    text: "Stop".into(),
                },
            ],
            2,
            4,
        );
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].text, "Hello there friend");
        assert_eq!((result[0].start, result[0].end), (0.0, 1.0));
        assert_eq!(result[1].text, "Stop");
    }

    #[test]
    fn word_range_is_clamped_to_one_through_twelve() {
        assert_eq!(super::word_count_at(-1), 1);
        assert_eq!(super::word_count_at(0), 1);
        assert_eq!(super::word_count_at(11), 12);
        assert_eq!(super::word_count_at(100), 12);
    }

    #[test]
    fn imported_srt_preserves_short_cues_and_multiline_text() {
        let cues = crate::srt::parse(
            "1\n00:00:01,000 --> 00:00:01,100\nOlá\nAção\n\n2\n00:00:02,000 --> 00:00:03,000\nFim\n",
        );
        let commands = super::srt_commands(cues.clone(), (0.35, 0.04), None);
        assert_eq!(commands.len(), 1, "one edit, so one undo takes them all");
        let mut bench = crate::doc_view::bench::Bench::new();
        bench.apply(&concat_doc::commands::Command::Batch { commands });
        let exported = crate::srt::write(&crate::srt::title_cues(bench.doc(), None));
        assert_eq!(crate::srt::parse(&exported), cues);
        assert_eq!(crate::srt::title_cues(bench.doc(), None).len(), 2);
    }

    /// The panel floats over a live editor: a clip with sound selected
    /// since the panel's clip was chosen is the one it shows and runs; a
    /// pick from its list holds until the selection moves again; and a
    /// chosen clip gone from the timeline is not run unseen.
    #[test]
    fn the_captioned_clip_follows_a_new_selection_of_a_clip_with_sound() {
        let sounds = |id: &str| ["a", "b", "c"].contains(&id);
        let follow = |selected: Option<&str>, chosen_with: Option<&str>, clip: Option<&str>| {
            super::follow_selection(selected.map(str::to_owned), chosen_with, clip, sounds)
        };
        // Opened on A, A still selected: A.
        assert_eq!(
            follow(Some("a"), Some("a"), Some("a")).as_deref(),
            Some("a")
        );
        // B selected on the timeline since: B.
        assert_eq!(
            follow(Some("b"), Some("a"), Some("a")).as_deref(),
            Some("b")
        );
        // C picked from the list with B selected: C, until the selection moves.
        assert_eq!(
            follow(Some("b"), Some("b"), Some("c")).as_deref(),
            Some("c")
        );
        // A title selected - no sound - leaves the choice alone.
        assert_eq!(
            follow(Some("t"), Some("b"), Some("c")).as_deref(),
            Some("c")
        );
        // The chosen clip deleted: nothing to run, rather than a clip unseen.
        assert_eq!(follow(None, None, Some("gone")), None);
    }

    /// Row 0 is "Auto-detect", and a language's row reads back as the
    /// same language; a code the list lacks, or a row past it, is heard.
    #[test]
    fn a_language_row_reads_back_as_its_code() {
        assert_eq!(super::language_row(None), 0);
        assert_eq!(super::language_row(Some("klingon")), 0);
        assert_eq!(super::language_at(0), None);
        assert_eq!(super::language_at(-1), None);
        assert_eq!(super::language_at(100_000), None);
        let row = super::language_row(Some("id"));
        assert!(row > 0);
        assert_eq!(super::language_at(row as i32).as_deref(), Some("id"));
        assert_eq!(
            concat_speech::transcribe::LANGUAGES[row - 1].1,
            "Bahasa Indonesia"
        );
    }

    #[test]
    fn imported_srt_ignores_empty_captions() {
        let cues = vec![crate::srt::Cue {
            start: concat_doc::Tick::ZERO,
            end: crate::doc_view::tick(1.0),
            text: "  ".into(),
        }];
        assert!(super::srt_commands(cues, (0.35, 0.04), None).is_empty());
    }

    /// A clip in the voice list is its file and where it starts, in
    /// minutes and seconds, with hours once there are any.
    #[test]
    fn a_voice_is_named_by_its_file_and_where_it_starts() {
        assert_eq!(source_label("Interview.mp4", 0.0), "Interview.mp4 · 0:00");
        assert_eq!(source_label("Interview.mp4", 72.9), "Interview.mp4 · 1:12");
        assert_eq!(source_label("Talk.wav", 3_725.0), "Talk.wav · 1:02:05");
        assert_eq!(source_label("Talk.wav", -1.0), "Talk.wav · 0:00");
    }

    /// A script becomes one caption per sentence, a hand line break is
    /// kept, a long sentence wraps at its words, and each line is held for
    /// its reading time within one to seven seconds.
    #[test]
    fn a_script_is_cut_into_readable_lines() {
        let lines = script_captions(
            "Hello there. This is version 3.5, mind!\n\nA sentence that runs on for far \
             longer than a caption line has any business running on for. Ok?",
        );
        let text: Vec<&str> = lines.iter().map(|(line, _)| line.as_str()).collect();
        assert_eq!(
            text,
            [
                "Hello there.",
                "This is version 3.5, mind!",
                "A sentence that runs on for far longer",
                "than a caption line has any business",
                "running on for.",
                "Ok?",
            ]
        );
        assert!(
            lines
                .iter()
                .all(|(_, seconds)| (1.0..=7.0).contains(seconds))
        );
        assert_eq!(lines[0].1, 1.0);
        assert!(lines[2].1 > lines[0].1);
        assert!(script_captions("  \n ").is_empty());
        assert_eq!(script_captions("你好。再见！").len(), 2);
    }
}
