commands_st = [
    'python condition_decode.py --decode_type "spatiotemporal" --option "(stim)sound2image" --train_roi "stim_sound_LS" --test_rois "stim_image_LS" ',
    'python condition_decode.py --decode_type "spatiotemporal" --option "(stim)sound2text" --train_roi "stim_sound_LS" --test_rois "stim_text_LS" ',

    'python condition_decode.py --decode_type "spatiotemporal" --option "(stim)image2sound" --train_roi "stim_image_LS" --test_rois "stim_sound_LS" ',
    'python condition_decode.py --decode_type "spatiotemporal" --option "(stim)image2text" --train_roi "stim_image_LS" --test_rois "stim_text_LS" ',

    'python condition_decode.py --decode_type "spatiotemporal" --option "(stim)text2sound" --train_roi "stim_text_LS" --test_rois "stim_sound_LS" ',
    'python condition_decode.py --decode_type "spatiotemporal" --option "(stim)text2image" --train_roi "stim_text_LS" --test_rois "stim_image_LS" ',
]

commands_sw = [
    'python condition_decode.py --decode_type "sliding_window" --option "(stim)sound2image" --train_roi "stim_sound_LS" --test_rois "stim_image_LS" ',
    'python condition_decode.py --decode_type "sliding_window" --option "(stim)sound2text" --train_roi "stim_sound_LS" --test_rois "stim_text_LS" ',

    'python condition_decode.py --decode_type "sliding_window" --option "(stim)image2sound" --train_roi "stim_image_LS" --test_rois "stim_sound_LS" ',
    'python condition_decode.py --decode_type "sliding_window" --option "(stim)image2text" --train_roi "stim_image_LS" --test_rois "stim_text_LS" ',

    'python condition_decode.py --decode_type "sliding_window" --option "(stim)text2sound" --train_roi "stim_text_LS" --test_rois "stim_sound_LS" ',
    'python condition_decode.py --decode_type "sliding_window" --option "(stim)text2image" --train_roi "stim_text_LS" --test_rois "stim_image_LS" ',
]
commands = commands_st.extend(commands_sw)

