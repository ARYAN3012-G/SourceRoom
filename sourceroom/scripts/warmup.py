"""Download/load models before serving users. Use MODEL_DEVICE=cuda for this laptop."""
from src.retrieval import embed, reranking_model, MODEL_LOCK

if __name__ == '__main__':
    print('Loading multilingual embeddings…', flush=True)
    vector = embed(['Hello. नमस्ते। Hola. こんにちは。'], query=True)
    print(f'Embeddings ready: {vector.shape[1]} dimensions.', flush=True)
    with MODEL_LOCK:
        scores = reranking_model().predict([('What is the capital of India?', 'भारत की राजधानी नई दिल्ली है।')])
    print('Multilingual reranker ready.', flush=True)
