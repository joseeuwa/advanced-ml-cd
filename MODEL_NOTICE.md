# Model attribution and licensing

The model used by this project is [CardiffNLP Twitter RoBERTa Base Sentiment Latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest), credited to Cardiff NLP and its authors. The [original model card](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) identifies the model license as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The model downloaded by the build is the [Xenova INT8 ONNX export](https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest), pinned at revision f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445. The weight conversion to ONNX and quantization are from that upstream export. The application adds preprocessing and an HTTP wrapper. The MIT license in this repository covers the application code. The model and tokenizer retain their applicable upstream terms.
