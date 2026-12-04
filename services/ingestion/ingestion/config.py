import os

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:19092")
TOPIC_ARTICLES = os.getenv("TOPIC_ARTICLES", "articles.raw")
TOPIC_DLQ = os.getenv("TOPIC_DLQ", "articles.dlq")
CONSUMER_GROUP = os.getenv("CONSUMER_GROUP", "ingestion-worker")
OPENSEARCH_URL = os.getenv("OPENSEARCH_URL", "http://localhost:9200")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
INDEX_NAME = os.getenv("INDEX_NAME", "chunks")
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
REDIS_URL = os.getenv("REDIS_URL")  # optional: bump the corpus version so cached answers are invalidated
