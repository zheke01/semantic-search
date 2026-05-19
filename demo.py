"""
Демонстрационная версия системы семантического поиска.

Работает без внешних зависимостей для быстрого тестирования.
Использует простый алгоритм TF-IDF вместо нейросетевых эмбеддингов.
"""

import math
from typing import List, Tuple
from collections import defaultdict


class SimpleSemanticSearch:
    """Упрощенная система поиска на основе TF-IDF и косинусного сходства."""
    
    def __init__(self):
        """Инициализация поисковой системы."""
        self.documents = []
        self.doc_vectors = []
        self.word_index = {}  # Индекс слов для быстрого поиска
        print("Инициализация системы семантического поиска...")
    
    def preprocess_text(self, text: str) -> List[str]:
        """
        Предварительная обработка текста.
        
        Args:
            text: Исходный текст
        
        Returns:
            Список слов в нижнем регистре
        """
        # Простая токенизация
        words = text.lower().split()
        # Удаляем пунктуацию
        cleaned_words = []
        for word in words:
            word = ''.join(c for c in word if c.isalpha() or c.isdigit() or c == '-')
            if word:
                cleaned_words.append(word)
        return cleaned_words
    
    def compute_tf_idf(self, docs: List[str]) -> Tuple[List[dict], dict]:
        """
        Вычислить TF-IDF векторы для документов.
        
        Args:
            docs: Список документов
        
        Returns:
            Кортеж (список TF-IDF векторов, индекс слов)
        """
        all_words = set()
        tokenized_docs = []
        
        # Токенизируем все документы
        for doc in docs:
            tokens = self.preprocess_text(doc)
            tokenized_docs.append(tokens)
            all_words.update(tokens)
        
        # Создаем индекс слов
        word_to_id = {word: idx for idx, word in enumerate(sorted(all_words))}
        
        # Вычисляем IDF для каждого слова
        idf = {}
        n_docs = len(docs)
        for word in all_words:
            docs_with_word = sum(1 for tokens in tokenized_docs if word in tokens)
            # Избегаем деления на ноль
            if docs_with_word > 0:
                idf[word] = math.log(n_docs / docs_with_word) + 1
            else:
                idf[word] = 1
        
        # Вычисляем TF-IDF векторы
        vectors = []
        for tokens in tokenized_docs:
            # Вычисляем TF (Term Frequency)
            tf = defaultdict(int)
            for token in tokens:
                tf[token] += 1
            
            # Нормализуем TF
            doc_len = len(tokens)
            if doc_len > 0:
                for token in tf:
                    tf[token] /= doc_len
            
            # Создаем TF-IDF вектор
            vector = {}
            for word in all_words:
                if word in tf:
                    vector[word] = tf[word] * idf[word]
                else:
                    vector[word] = 0
            
            vectors.append(vector)
        
        return vectors, word_to_id, idf
    
    def cosine_similarity(self, vec1: dict, vec2: dict) -> float:
        """
        Вычислить косинусное сходство между двумя векторами.
        
        Args:
            vec1: Первый вектор
            vec2: Второй вектор
        
        Returns:
            Оценка сходства от 0 до 1
        """
        # Получаем все уникальные слова из обоих векторов
        all_words = set(vec1.keys()) | set(vec2.keys())
        
        if not all_words:
            return 0.0
        
        # Вычисляем скалярное произведение
        dot_product = sum(vec1.get(word, 0) * vec2.get(word, 0) for word in all_words)
        
        # Вычисляем нормы
        norm1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
        norm2 = math.sqrt(sum(v ** 2 for v in vec2.values()))
        
        # Избегаем деления на ноль
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        # Вычисляем косинусное сходство
        return dot_product / (norm1 * norm2)
    
    def add_documents(self, documents: List[str]) -> None:
        """
        Добавить документы в систему.
        
        Args:
            documents: Список текстовых документов
        """
        print(f"\nДобавление {len(documents)} документов...")
        self.documents = documents
        self.doc_vectors, self.word_index, self.idf = self.compute_tf_idf(documents)
        print(f"Успешно добавлено {len(documents)} документов")
    
    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float, int]]:
        """
        Выполнить поиск документов по запросу.
        
        Args:
            query: Текстовый запрос
            top_k: Количество результатов (топ-К)
        
        Returns:
            Список кортежей (текст_документа, score, номер_документа)
        """
        if not self.documents:
            return []
        
        # Генерируем TF-IDF вектор для запроса
        query_tokens = self.preprocess_text(query)
        query_vector = {}
        
        # Вычисляем TF для запроса
        tf = defaultdict(int)
        for token in query_tokens:
            tf[token] += 1
        
        query_len = len(query_tokens)
        if query_len > 0:
            for token in tf:
                tf[token] /= query_len
        
        # Создаем TF-IDF вектор запроса
        for word in self.word_index:
            if word in tf:
                query_vector[word] = tf[word] * self.idf.get(word, 1)
            else:
                query_vector[word] = 0
        
        # Вычисляем сходство со всеми документами
        scores = []
        for idx, doc_vector in enumerate(self.doc_vectors):
            similarity = self.cosine_similarity(query_vector, doc_vector)
            scores.append((idx, similarity))
        
        # Сортируем по сходству
        scores.sort(key=lambda x: x[1], reverse=True)
        
        # Возвращаем топ-К результатов
        results = []
        for idx, score in scores[:top_k]:
            results.append((self.documents[idx], score, idx + 1))
        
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
    """Главная функция с интерактивным интерфейсом."""
    
    # Пример русскоязычных документов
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
    
    # Инициализируем поисковую систему
    engine = SimpleSemanticSearch()
    engine.add_documents(documents)
    
    print("\n" + "="*80)
    print("Демонстрационная система семантического поиска")
    print("(использует TF-IDF, встроенные функции Python)")
    print("Введите 'выход' или 'exit' для завершения.")
    print("="*80 + "\n")
    
    # Интерактивный режим
    while True:
        try:
            query = input("Введите поисковый запрос: ").strip()
            
            if query.lower() in ['выход', 'exit', 'quit']:
                print("Спасибо за использование системы поиска. До встречи!")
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
