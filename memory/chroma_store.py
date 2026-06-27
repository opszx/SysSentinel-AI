import chromadb
import time
from datetime import datetime
from uuid import uuid4


class ChromaStore:
    """
    Long-term semantic memory for the OS Agent.

    Stores meaningful events as natural language narratives.
    Retrieves similar past events using vector similarity search.

    The difference from SQLite:
    SQLite answers: "What happened at 3pm yesterday?"
    ChromaDB answers: "What situations were similar to this one?"
    """

    def __init__(self, path: str = "./chroma_db"):
        self.client = chromadb.PersistentClient(path=path)
        # PersistentClient saves to disk — survives restarts
        # Same as SQLite — you never lose your memory

        self.collection = self.client.get_or_create_collection(
            name="os_events",
            metadata={"hnsw:space": "cosine"}
            # cosine distance = measures angle between vectors
            # Perfect for semantic similarity — two sentences
            # saying the same thing point in the same direction
        )
        print(f"ChromaDB initialized. "
              f"Events stored: {self.collection.count()}")

    def store_event(self, situation: str,
                    action_taken: str,
                    outcome: str,
                    success: bool,
                    metadata: dict = None):
        """
        Stores a complete agent decision event.

        situation:    what was happening ("RAM at 89%, Chrome using 4GB")
        action_taken: what the agent did ("freed page cache, renice Chrome")
        outcome:      what happened ("RAM dropped to 74%, system stable")
        success:      did it work?
        """
        # Build a rich natural language document
        # The richer the text, the better semantic search works
        document = f"""
SITUATION: {situation}
ACTION TAKEN: {action_taken}
OUTCOME: {outcome}
SUCCESS: {'Yes' if success else 'No'}
TIMESTAMP: {datetime.now().strftime('%Y-%m-%d %H:%M')}
        """.strip()

        event_id = f"event_{uuid4().hex[:8]}"

        meta = {
            "timestamp": time.time(),
            "success": int(success),
            "situation_type": metadata.get("type", "general") if metadata else "general"
        }

        self.collection.add(
            documents=[document],
            metadatas=[meta],
            ids=[event_id]
        )

        return event_id

    def query_similar_events(self,
                              current_situation: str,
                              n_results: int = 3) -> list:
        """
        Finds past events semantically similar to current situation.

        This is the RAG part — retrieval augmented generation.
        The Planner Agent calls this before making decisions.

        Returns list of relevant past events as strings.
        """
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_texts=[current_situation],
            n_results=min(n_results, self.collection.count())
        )

        if not results['documents'] or not results['documents'][0]:
            return []

        # Combine document text with similarity score
        events = []
        for doc, distance in zip(
            results['documents'][0],
            results['distances'][0]
        ):
            # distance is 0-2 in cosine space
            # convert to similarity: 1 = identical, 0 = unrelated
            similarity = round(1 - (distance / 2), 2)
            if similarity > 0.3:  # only include if reasonably similar
                events.append({
                    'content': doc,
                    'similarity': similarity
                })

        return events

    def get_recent_events(self, n: int = 5) -> list:
        """Returns the N most recent stored events"""
        if self.collection.count() == 0:
            return []

        results = self.collection.get(
            limit=n,
            include=['documents', 'metadatas']
        )

        events = []
        for doc, meta in zip(
            results['documents'],
            results['metadatas']
        ):
            events.append({'content': doc, 'metadata': meta})

        return sorted(events,
                      key=lambda x: x['metadata'].get('timestamp', 0),
                      reverse=True)

    def get_stats(self) -> dict:
        return {
            'total_events': self.collection.count()
        }