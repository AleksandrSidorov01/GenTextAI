"""Тематическая кластеризация вопросов и ответов."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from typing import Any

from .ranking import calculate_relevance_score, cosine_similarity, normalize_text

logger = logging.getLogger("GenTextAI.Clustering")


class TopicCluster:
    """Кластер тематически похожих вопросов."""
    
    def __init__(self, cluster_id: str, topic_keywords: list[str]) -> None:
        self.cluster_id = cluster_id
        self.topic_keywords = topic_keywords
        self.questions: list[str] = []
        self.answers: list[str] = []
        self.patterns: list[str] = []
        self.weight: float = 1.0
        self.usage_count: int = 0
    
    def add_question(self, question: str, answer: str | None = None) -> None:
        """Добавляет вопрос в кластер."""
        if question not in self.questions:
            self.questions.append(question)
            if answer:
                self.answers.append(answer)
            self.usage_count += 1
    
    def add_pattern(self, pattern: str) -> None:
        """Добавляет паттерн в кластер."""
        if pattern not in self.patterns:
            self.patterns.append(pattern)
    
    def get_representative_question(self) -> str:
        """Возвращает наиболее репрезентативный вопрос кластера."""
        if not self.questions:
            return ""
        # Возвращаем первый вопрос или самый короткий (обычно более общий)
        return min(self.questions, key=len)
    
    def to_dict(self) -> dict[str, Any]:
        """Преобразует кластер в словарь для сохранения."""
        return {
            "cluster_id": self.cluster_id,
            "topic_keywords": self.topic_keywords,
            "questions": self.questions,
            "answers": self.answers,
            "patterns": self.patterns,
            "weight": self.weight,
            "usage_count": self.usage_count,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TopicCluster:
        """Создает кластер из словаря."""
        cluster = cls(data["cluster_id"], data.get("topic_keywords", []))
        cluster.questions = data.get("questions", [])
        cluster.answers = data.get("answers", [])
        cluster.patterns = data.get("patterns", [])
        cluster.weight = data.get("weight", 1.0)
        cluster.usage_count = data.get("usage_count", 0)
        return cluster


def extract_keywords(text: str, top_n: int = 5) -> list[str]:
    """
    Извлекает ключевые слова из текста.
    
    Args:
        text: Исходный текст
        top_n: Количество ключевых слов
    
    Returns:
        Список ключевых слов
    """
    tokens = normalize_text(text, remove_stopwords=True)
    if not tokens:
        return []
    
    # Подсчитываем частоту слов
    word_freq = Counter(tokens)
    
    # Возвращаем топ-N наиболее частых слов
    return [word for word, _ in word_freq.most_common(top_n)]


def cluster_questions(
    questions: list[tuple[str, str | None]],
    similarity_threshold: float = 0.6,
    min_cluster_size: int = 2,
) -> list[TopicCluster]:
    """
    Кластеризует вопросы по темам.
    
    Args:
        questions: Список кортежей (вопрос, ответ)
        similarity_threshold: Порог схожести для объединения в кластер
        min_cluster_size: Минимальный размер кластера
    
    Returns:
        Список кластеров
    """
    if not questions:
        return []
    
    clusters: list[TopicCluster] = []
    processed = set()
    
    for question, answer in questions:
        if question.lower() in processed:
            continue
        
        # Извлекаем ключевые слова
        keywords = extract_keywords(question)
        if not keywords:
            continue
        
        # Ищем подходящий кластер
        best_cluster = None
        best_similarity = 0.0
        
        for cluster in clusters:
            # Вычисляем схожесть через ключевые слова
            cluster_keywords = set(cluster.topic_keywords)
            question_keywords = set(keywords)
            
            if not cluster_keywords or not question_keywords:
                continue
            
            # Простая метрика схожести через пересечение ключевых слов
            intersection = cluster_keywords & question_keywords
            union = cluster_keywords | question_keywords
            similarity = len(intersection) / len(union) if union else 0.0
            
            # Также проверяем схожесть с вопросами в кластере
            for cluster_question in cluster.questions:
                question_sim = calculate_relevance_score(question, cluster_question)
                similarity = max(similarity, question_sim * 0.7)  # Взвешиваем
            
            if similarity > best_similarity and similarity >= similarity_threshold:
                best_similarity = similarity
                best_cluster = cluster
        
        # Создаем новый кластер или добавляем в существующий
        if best_cluster:
            best_cluster.add_question(question, answer)
            # Обновляем ключевые слова кластера
            all_keywords = set(best_cluster.topic_keywords) | set(keywords)
            best_cluster.topic_keywords = list(all_keywords)[:10]  # Ограничиваем до 10
        else:
            cluster_id = f"topic_{len(clusters) + 1}"
            new_cluster = TopicCluster(cluster_id, keywords)
            new_cluster.add_question(question, answer)
            clusters.append(new_cluster)
        
        processed.add(question.lower())
    
    # Фильтруем кластеры по минимальному размеру
    filtered_clusters = [c for c in clusters if len(c.questions) >= min_cluster_size]
    
    logger.info(f"Создано {len(filtered_clusters)} тематических кластеров из {len(questions)} вопросов")
    
    return filtered_clusters


def find_similar_clusters(
    question: str,
    clusters: list[TopicCluster],
    similarity_threshold: float = 0.5,
) -> list[TopicCluster]:
    """
    Находит кластеры, похожие на вопрос.
    
    Args:
        question: Вопрос пользователя
        clusters: Список кластеров
        similarity_threshold: Порог схожести
    
    Returns:
        Список похожих кластеров, отсортированных по релевантности
    """
    question_keywords = set(extract_keywords(question))
    similar_clusters = []
    
    for cluster in clusters:
        cluster_keywords = set(cluster.topic_keywords)
        
        if not cluster_keywords or not question_keywords:
            continue
        
        # Вычисляем схожесть через ключевые слова
        intersection = cluster_keywords & question_keywords
        union = cluster_keywords | question_keywords
        keyword_similarity = len(intersection) / len(union) if union else 0.0
        
        # Вычисляем схожесть с вопросами в кластере
        max_question_similarity = 0.0
        for cluster_question in cluster.questions:
            similarity = calculate_relevance_score(question, cluster_question)
            max_question_similarity = max(max_question_similarity, similarity)
        
        # Комбинируем метрики
        combined_similarity = (keyword_similarity * 0.4) + (max_question_similarity * 0.6)
        
        if combined_similarity >= similarity_threshold:
            similar_clusters.append((cluster, combined_similarity))
    
    # Сортируем по схожести
    similar_clusters.sort(key=lambda x: x[1], reverse=True)
    
    return [cluster for cluster, _ in similar_clusters]


def build_clusters_from_db(db: dict[str, Any]) -> list[TopicCluster]:
    """
    Строит кластеры из базы данных.
    
    Args:
        db: База данных
    
    Returns:
        Список кластеров
    """
    questions: list[tuple[str, str | None]] = []
    
    # Собираем вопросы из паттернов
    for response in db.get("responses", []):
        patterns = response.get("patterns", [])
        answers = response.get("answers", [])
        for pattern in patterns:
            answer = answers[0] if answers else None
            questions.append((pattern, answer))
    
    # Собираем вопросы из памяти
    for entry in db.get("conversation_memory", []):
        user_input = entry.get("user_input", "")
        answer = entry.get("answer", "")
        if user_input:
            questions.append((user_input, answer))
    
    # Кластеризуем
    clusters = cluster_questions(questions, similarity_threshold=0.6, min_cluster_size=2)
    
    return clusters


def get_related_questions(
    question: str,
    clusters: list[TopicCluster],
    max_results: int = 5,
) -> list[str]:
    """
    Находит связанные вопросы из похожих кластеров.
    
    Args:
        question: Вопрос пользователя
        clusters: Список кластеров
        max_results: Максимальное количество результатов
    
    Returns:
        Список связанных вопросов
    """
    similar_clusters = find_similar_clusters(question, clusters)
    
    related_questions = []
    for cluster in similar_clusters[:3]:  # Берем топ-3 кластера
        for cluster_question in cluster.questions:
            if cluster_question.lower() != question.lower():
                related_questions.append(cluster_question)
                if len(related_questions) >= max_results:
                    return related_questions
    
    return related_questions[:max_results]

