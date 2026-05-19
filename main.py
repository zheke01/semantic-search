"""
Система семантического поиска с использованием Qdrant и sentence-transformers.

Описание:
- Использует модель эмбеддингов all-MiniLM-L6-v2 для преобразования текста в векторы
- Хранит векторы в in-memory базе данных Qdrant
- Поддерживает поиск по семантическому сходству (cosine similarity)
"""

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from typing import List, Tuple
import uuid


class SemanticSearchEngine:
    """Система семантического поиска на основе трансформаторов и Qdrant."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", collection_name: str = "documents"):
        """
        Инициализация движка поиска.
        
        Args:
            model_name: Название модели SentenceTransformer
            collection_name: Название коллекции в Qdrant
        """
        # Инициализируем модель эмбеддингов
        print(f"Загрузка модели {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        # Инициализируем in-memory Qdrant
        print("Инициализация Qdrant in-memory базы данных...")
        self.client = QdrantClient(":memory:")
        self.collection_name = collection_name
        
        # Создаем коллекцию для хранения документов
        self.client.recreate_collection(
            collection_name=collection_name,
            vectors_config={
                "size": self.embedding_dim,
                "distance": "Cosine"  # Используем косинусное сходство
            }
        )
        
        self.documents = []  # Сохраняем исходные тексты документов
    
    def add_documents(self, documents: List[str]) -> None:
        """
        Добавить документы в базу данных.
        
        Args:
            documents: Список текстовых документов
        """
        print(f"\nДобавление {len(documents)} документов в базу...")
        
        # Генерируем эмбеддинги для всех документов
        embeddings = self.model.encode(documents, convert_to_tensor=False)
        
        # Подготавливаем данные для Qdrant
        points = []
        for idx, (doc, embedding) in enumerate(zip(documents, embeddings)):
            point_id = idx + 1
            points.append({
                "id": point_id,
                "vector": embedding.tolist(),
                "payload": {"text": doc}
            })
        
        # Загружаем данные в Qdrant
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        
        self.documents = documents
        print(f"✓ Успешно добавлено {len(documents)} документов")
    
    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float, int]]:
        """
        Поиск наиболее релевантных документов по запросу.
        
        Args:
            query: Текстовый запрос
            top_k: Количество результатов (по умолчанию топ-3)
        
        Returns:
            Список кортежей (текст_документа, score, номер_документа)
        """
        # Генерируем эмбеддинг для запроса
        query_embedding = self.model.encode(query, convert_to_tensor=False).tolist()
        
        # Выполняем поиск в Qdrant
        search_results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=top_k,
            with_payload=True
        )
        
        # Форматируем результаты
        results = []
        for idx, result in enumerate(search_results, 1):
            doc_text = result.payload["text"]
            score = result.score  # Cosine similarity score
            doc_id = result.id
            results.append((doc_text, score, doc_id))
        
        return results
    
    def display_results(self, query: str, results: List[Tuple[str, float, int]]) -> None:
        """
        Красиво выводить результаты поиска.
        
        Args:
            query: Исходный запрос
            results: Результаты поиска
        """
        print(f"\n{'='*80}")
        print(f"Поиск по запросу: '{query}'")
        print(f"{'='*80}")
        
        if not results:
            print("Результаты не найдены.")
            return
        
        for rank, (text, score, doc_id) in enumerate(results, 1):
            print(f"\n{rank}. Документ #{doc_id} (Score: {score:.4f})")
            print(f"   {text}")
        
        print(f"\n{'='*80}\n")


def main():
    """Главная функция с CLI интерфейсом."""
    
    # Пример русскоязычных документов о домашних животных и других темах
    documents = [
        "Кошка - это независимое животное, которое любит спать на солнечном подоконнике.",
        "Собака - верный друг человека, который всегда рад встрече с хозяином.",
        "Попугай может выучить новые слова и повторить их много раз.",
        "Рыбы живут в воде и требуют регулярной чистки аквариума.",
        "Черепаха - долгоживущее животное, которое может прожить более 50 лет.",
        "Кролик предпочитает морковь и другие овощи, очень активен по ночам.",
        "Мороженое - это популярное летнее лакомство, которое бывает разных вкусов.",
        "Компьютер - незаменимый инструмент для работы и общения в интернете.",
        "Книга расширяет кругозор и помогает развивать воображение и мышление.",
        "Музыка поднимает настроение и помогает расслабиться после трудного дня."
    ]
    
    # Инициализируем движок поиска
    engine = SemanticSearchEngine()
    
    # Добавляем документы
    engine.add_documents(documents)
    
    print("\n" + "="*80)
    print("Добро пожаловать в систему семантического поиска!")
    print("Введите 'выход' или 'exit' для завершения.")
    print("="*80 + "\n")
    
    # Интерактивный режим
    while True:
        try:
            query = input("Введите поисковый запрос: ").strip()
            
            if query.lower() in ['выход', 'exit', 'quit']:
                print("Спасибо за использование системы поиска! До встречи!")
                break
            
            if not query:
                print("Пожалуйста, введите непустой запрос.\n")
                continue
            
            # Выполняем поиск
            results = engine.search(query, top_k=3)
            
            # Выводим результаты
            engine.display_results(query, results)
            
        except KeyboardInterrupt:
            print("\n\nПрограмма прервана пользователем. До встречи!")
            break
        except Exception as e:
            print(f"\nОшибка при выполнении поиска: {e}\n")


if __name__ == "__main__":
    main()
