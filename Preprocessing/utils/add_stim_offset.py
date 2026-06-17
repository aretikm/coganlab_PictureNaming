"""
add_stimulus_offset.py

Adds StimulusOffset events to BIDS events.tsv files based on known stimulus durations.

For each Stimulus/* row, a new StimulusOffset/* row is inserted immediately after it with:
    onset      = stimulus onset + stimulus duration
    duration   = 0.0
    trial_type = StimulusOffset/<filename>/<modality>/<condition>
    value      = original stimulus value + 100  (e.g. 48 → 148)
    sample     = round(new_onset * sfreq)

Sound durations are hard-coded in SOUND_DURATIONS (keyed by stem, e.g. 'duck').
Add new entries there as needed.

Usage
-----
# Dry run (preview without writing):
python add_stim_offset.py --bids_root /path/to/bids --subject D0080 --dry_run

# Run for real on one subject:
python add_stim_offset.py --bids_root /path/to/bids  --subject D0080

# Run for all subjects:
python add_stim_offset.py --bids_root /path/to/BIDS --all_subjects

# Override sampling rate (default: 2048 Hz):
python add_stim_offset.py --bids_root /path/to/BIDS --subject D0001 --sfreq 2000
"""

import os
import argparse
import logging
import shutil
import sys
from pathlib import Path

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Modality duration defaults (seconds)
# ─────────────────────────────────────────────
DEFAULT_IMAGE_DURATION = 1   # seconds — adjust if your paradigm differs
DEFAULT_TEXT_DURATION  = 1   # seconds — adjust if your paradigm differs

# Known sound durations keyed by stimulus stem (without extension).
# The lookup strips the extension from the filename in the trial_type before matching.
SOUND_DURATIONS = {
    "apple":    0.636,
    "duck":     0.554,
    "star":     0.766,
    "umbrella": 0.848,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Add StimulusOffset events to BIDS events.tsv files"
    )
    parser.add_argument("--bids_root", type=str, required=True,
                        help="Path to BIDS root directory")
    parser.add_argument("--subject", type=str, default=None,
                        help="Single subject ID (e.g. D0001). Mutually exclusive with --all_subjects.")
    parser.add_argument("--all_subjects", action="store_true",
                        help="Process all subjects found under bids_root/sub-*")
    parser.add_argument("--sfreq", type=float, default=2048.0,
                        help="Sampling frequency in Hz used to compute the 'sample' column (default: 2048)")
    parser.add_argument("--image_duration", type=float, default=DEFAULT_IMAGE_DURATION,
                        help=f"Duration (s) of image stimuli (default: {DEFAULT_IMAGE_DURATION})")
    parser.add_argument("--text_duration", type=float, default=DEFAULT_TEXT_DURATION,
                        help=f"Duration (s) of text stimuli (default: {DEFAULT_TEXT_DURATION})")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print what would be done without writing files.")
    parser.add_argument("--no_backup", action="store_true",
                        help="Skip creating .bak backups of the original tsv files.")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def get_stimulus_duration(trial_type: str, modality: str, filename: str,
                          image_dur: float, text_dur: float) -> float | None:
    """
    Return duration in seconds for a Stimulus event, or None if unknown.

    trial_type example: 'Stimulus/duck.png/image/ListenSpeak'
    modality:           'image' | 'text' | 'sound'
    filename:           'duck.png' | 'duck.wav'
    """
    if modality == "image":
        return image_dur
    elif modality == "text":
        return text_dur
    elif modality == "sound":
        stem = Path(filename).stem  # 'duck.wav' → 'duck'
        if stem in SOUND_DURATIONS:
            return SOUND_DURATIONS[stem]
        else:
            logger.warning(
                f"No duration found for sound file '{filename}' (stem: '{stem}'). "
                f"Add it to SOUND_DURATIONS at the top of this script. "
                f"Skipping StimulusOffset for: {trial_type}"
            )
            return None
    else:
        logger.warning(f"Unknown modality '{modality}' in: {trial_type}. Skipping.")
        return None


def build_offset_row(stim_row: pd.Series, duration_s: float, sfreq: float) -> pd.Series:
    """
    Build a new StimulusOffset row from a Stimulus row.

    trial_type structure: Stimulus/<filename>/<modality>/<condition>
    → StimulusOffset/<filename>/<modality>/<condition>
    """
    new_onset = stim_row["onset"] + duration_s
    new_sample = round(new_onset * sfreq)

    # Replace 'Stimulus' prefix with 'StimulusOffset'
    new_trial_type = "StimulusOffset" + stim_row["trial_type"][len("Stimulus"):]

    # Offset value code: original + 100 to avoid collisions
    try:
        new_value = int(stim_row["value"]) + 100
    except (ValueError, KeyError):
        new_value = stim_row.get("value", "")

    return pd.Series({
        "onset":      new_onset,
        "duration":   0.0,
        "trial_type": new_trial_type,
        "value":      new_value,
        "sample":     new_sample,
    })


def process_events_tsv(tsv_path: str, image_dur: float, text_dur: float,
                       sfreq: float, dry_run: bool, no_backup: bool) -> int:
    """
    Add StimulusOffset rows to a single events.tsv.
    Returns number of offset rows added.
    """
    df = pd.read_csv(tsv_path, sep="\t")

    if "trial_type" not in df.columns:
        logger.warning(f"No 'trial_type' column in {tsv_path}. Skipping.")
        return 0

    # Already processed?
    if df["trial_type"].str.startswith("StimulusOffset").any():
        logger.info(f"StimulusOffset rows already present in {tsv_path}. Skipping.")
        return 0

    new_rows = []
    n_added = 0

    for idx, row in df.iterrows():
        if not str(row["trial_type"]).startswith("Stimulus/"):
            continue

        parts = row["trial_type"].split("/")
        # Expected: ['Stimulus', '<filename>', '<modality>', '<condition>']
        if len(parts) < 3:
            logger.warning(f"Unexpected trial_type format: {row['trial_type']}. Skipping.")
            continue

        filename = parts[1]
        modality = parts[2]

        duration_s = get_stimulus_duration(
            row["trial_type"], modality, filename,
            image_dur, text_dur
        )
        if duration_s is None:
            continue

        offset_row = build_offset_row(row, duration_s, sfreq)
        new_rows.append((idx, offset_row))
        n_added += 1

    if n_added == 0:
        logger.info(f"No new StimulusOffset rows to add for {tsv_path}")
        return 0

    # Insert offset rows immediately after their corresponding Stimulus row
    # Build new dataframe by iterating and splicing in offset rows
    out_rows = []
    offset_lookup = {idx: row for idx, row in new_rows}

    for idx, row in df.iterrows():
        out_rows.append(row)
        if idx in offset_lookup:
            out_rows.append(offset_lookup[idx])

    new_df = pd.DataFrame(out_rows).reset_index(drop=True)

    # Ensure correct column types
    new_df["onset"]    = new_df["onset"].astype(float)
    new_df["duration"] = new_df["duration"].astype(float)
    new_df["sample"]   = new_df["sample"].astype(int)

    if dry_run:
        logger.info(f"[DRY RUN] Would write {n_added} StimulusOffset rows to {tsv_path}")
        # Show a preview
        preview = new_df[new_df["trial_type"].str.startswith("StimulusOffset")].head(3)
        print(f"\n  Preview of new rows for {os.path.basename(tsv_path)}:")
        print(preview.to_string(index=False))
        print()
    else:
        # Backup original
        if not no_backup:
            backup_path = tsv_path + ".bak"
            shutil.copy2(tsv_path, backup_path)
            logger.debug(f"Backed up to {backup_path}")

        new_df.to_csv(tsv_path, sep="\t", index=False, float_format="%.15g")
        logger.info(f"Wrote {n_added} StimulusOffset rows → {tsv_path}")

    return n_added


def find_events_tsvs(bids_root: str, subject: str = None) -> list:
    """
    Find all events.tsv files under bids_root.
    If subject is given, restrict to that subject's folder.
    """
    root = Path(bids_root)
    if subject:
        # Normalise: BIDS uses sub-<label> folders
        label = subject.lstrip("sub-")
        pattern = f"sub-{label}/**/*_events.tsv"
    else:
        pattern = "sub-*/**/*_events.tsv"

    found = sorted(root.glob(pattern))
    return [str(p) for p in found]


def get_all_subjects(bids_root: str) -> list:
    return sorted([
        d.name.replace("sub-", "")
        for d in Path(bids_root).iterdir()
        if d.is_dir() and d.name.startswith("sub-")
    ])


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    args = parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )

    if args.subject is None and not args.all_subjects:
        logger.error("Specify --subject <ID> or --all_subjects.")
        sys.exit(1)

    # Find tsv files
    subject = args.subject
    tsv_files = find_events_tsvs(args.bids_root, subject=subject)

    if not tsv_files:
        logger.error(f"No events.tsv files found under {args.bids_root}" +
                     (f" for subject {subject}" if subject else ""))
        sys.exit(1)

    logger.info(f"Found {len(tsv_files)} events.tsv file(s) to process")
    if args.dry_run:
        logger.info("DRY RUN — no files will be modified")

    total_added = 0
    for tsv_path in tsv_files:
        logger.info(f"Processing: {tsv_path}")
        n = process_events_tsv(
            tsv_path,
            image_dur=args.image_duration,
            text_dur=args.text_duration,
            sfreq=args.sfreq,
            dry_run=args.dry_run,
            no_backup=args.no_backup,
        )
        total_added += n

    logger.info(f"Done. Total StimulusOffset rows {'that would be ' if args.dry_run else ''}added: {total_added}")


if __name__ == "__main__":
    main()