# I made a mistake of messing up which channels are bad and which are okay
# I need to recover the bad channels and remake the line filtered data
# The original data is in the BIDS directory
# The 'clean' channels are in the 'clean' derivatives folder

import os
import pandas as pd
import glob

BIDS_ROOT = r"C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS"
DERIVATIVES_ROOT = os.path.join(BIDS_ROOT, "derivatives", "clean")
output_root = os.path.join(BIDS_ROOT, "derivatives", "recovered_channels")


# subjects = ['D0092', 'D0118', 'D0126', 'D0130', 'D0131', 'D0134', 'D0137', 'D0138', 'D0139']
subjects=['D0139']


for sub in subjects:

    print(f"Processing subject: {sub}")

    raw_elec_path = glob.glob(
            os.path.join(BIDS_ROOT, f"sub-{sub}", "**", "*_electrodes.tsv")
        )[0]
    clean_elec_path = glob.glob(
            os.path.join(DERIVATIVES_ROOT, f"sub-{sub}", "**", "*_channels.tsv")
        )[0]

    print(f"Raw elec path: {raw_elec_path}")
    print(f"Clean elec path: {clean_elec_path}")

    raw_df = pd.read_csv(raw_elec_path, sep="\t")
    clean_df = pd.read_csv(clean_elec_path, sep="\t")

    raw_names = sorted(raw_df["name"].str.strip())
    clean_names = sorted(clean_df["name"].str.strip())
    
    print(f"Raw names: {len(raw_names)}")
    print(f"Clean names: {len(clean_names)}")

    removed = sorted(list(set(raw_names) - set(clean_names)))
    print(f"Removed names: {len(removed)}")

    print(f"Correct number removed? {len(removed) == len(raw_names) - len(clean_names)}")

    # Make output directory
    sub_out_dir = os.path.join(output_root, f"sub-{sub}")
    os.makedirs(sub_out_dir, exist_ok=True)

    # Save removed channels
    out_df = pd.DataFrame({"name": removed})
    out_df.to_csv(os.path.join(sub_out_dir, "bad_channels.tsv"),
                    sep="\t",
                    index=False)

    print(f"Found {len(removed)} bad channels")