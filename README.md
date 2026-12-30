# Hams 80M - Egyptian Arabic chat demo

Small 80M-parameter Egyptian Arabic chat model (SFT of Hams-80M, step 4600).
The app loads fp16 weights from https://huggingface.co/hamza-talal/hams-80m-sft-chat at startup
and runs inference on the server (NumPy, CPU).
