import subprocess

# commands = [
#     'python cca_decode.py --decode_type "sliding_window" --option "(stim)sound2image" --train_roi "stim_sound_LS" --test_rois "stim_image_LS" --root "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS"',
#     'python cca_decode.py --decode_type "sliding_window" --option "(stim)sound2text" --train_roi "stim_sound_LS" --test_rois "stim_text_LS" --root "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS"',

#     'python cca_decode.py --decode_type "sliding_window" --option "(stim)image2sound" --train_roi "stim_image_LS" --test_rois "stim_sound_LS" --root "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS"',
#     'python cca_decode.py --decode_type "sliding_window" --option "(stim)image2text" --train_roi "stim_image_LS" --test_rois "stim_text_LS" --root "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS"',

#     'python cca_decode.py --decode_type "sliding_window" --option "(stim)text2sound" --train_roi "stim_text_LS" --test_rois "stim_sound_LS" --root "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS"',
#     'python cca_decode.py --decode_type "sliding_window" --option "(stim)text2image" --train_roi "stim_text_LS" --test_rois "stim_image_LS" --root "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS"',
# ]


commands = [
    'python cca_decode.py --decode_type "sliding_window" --option "(stim)sound2image" --train_roi "stim_sound_LS" --test_rois "stim_image_LS" --use_musc',
    'python cca_decode.py --decode_type "sliding_window" --option "(stim)sound2text" --train_roi "stim_sound_LS" --test_rois "stim_text_LS" --use_musc',

    'python cca_decode.py --decode_type "sliding_window" --option "(stim)image2sound" --train_roi "stim_image_LS" --test_rois "stim_sound_LS" --use_musc',
    'python cca_decode.py --decode_type "sliding_window" --option "(stim)image2text" --train_roi "stim_image_LS" --test_rois "stim_text_LS" --use_musc',

    'python cca_decode.py --decode_type "sliding_window" --option "(stim)text2sound" --train_roi "stim_text_LS" --test_rois "stim_sound_LS" --use_musc',
    'python cca_decode.py --decode_type "sliding_window" --option "(stim)text2image" --train_roi "stim_text_LS" --test_rois "stim_image_LS" --use_musc',
]




for cmd in commands:
    # Runs each command sequentially; waits for it to finish
    subprocess.run(cmd, shell=True, check=True)