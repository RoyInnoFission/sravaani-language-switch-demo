# Small runtime profiles

Run python prepare_runtime_profiles.py from the repository root to copy these files into models/speech-selection. The acoustic encoders and tokenizer must be provisioned separately.

- telephone_mean.npy contains an aggregate telephone embedding center.
- telephone_verifier.npz contains the trained projection and enrollment/reply decision parameters. It contains no individual speaker template, recording, caller name or phone number. The trained telephone mode remains optional.
- vanpy_age_ann.npz contains numeric weights converted from the published VANPY TIMIT age model. Source https://huggingface.co/griko/age_reg_ann_ecapa_timit at revision 8cc4fc69b49870092c7043a211bf2d6a2ad5913d. Credit Gregory Koushnir and the VANPY contributors. The publisher licenses the model under Apache 2.0. The five Dense layers and scaler are unchanged by conversion.

The telephone profile was trained on weak call-channel labels and has documented false acceptance and rejection failures. The age display is an uncalibrated voice estimate. Neither output establishes a person's identity or actual age.

Large pretrained weights, recordings, individual voice embeddings and temporary feature caches are not included in this directory.
