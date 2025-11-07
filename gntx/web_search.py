"""Модуль для поиска информации в интернете."""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote

logger = logging.getLogger("GenTextAI.WebSearch")

try:
    import requests
    from bs4 import BeautifulSoup
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    logger.warning("requests и beautifulsoup4 не установлены. Веб-поиск недоступен.")


class WebSearcher:
    """Класс для поиска информации в интернете."""
    
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and REQUESTS_AVAILABLE
        self.session = requests.Session() if self.enabled else None
        if self.session:
            self.session.headers.update({
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            })
            logger.info("Веб-поиск инициализирован и готов к работе")
        else:
            if enabled and not REQUESTS_AVAILABLE:
                logger.warning("Веб-поиск отключен: не установлены requests и beautifulsoup4")
            elif not enabled:
                logger.info("Веб-поиск отключен пользователем")
    
    def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """
        Ищет информацию в интернете.
        
        Args:
            query: Поисковый запрос
            max_results: Максимальное количество результатов
        
        Returns:
            Список словарей с результатами поиска
        """
        if not self.enabled:
            logger.warning("Веб-поиск отключен или библиотеки не установлены")
            return []
        
        all_results = []
        
        try:
            # 1. Пробуем DuckDuckGo Instant Answer API
            logger.info(f"🔍 Поиск через DuckDuckGo API: {query}")
            results = self._search_duckduckgo(query, max_results)
            if results:
                logger.info(f"✅ DuckDuckGo API вернул {len(results)} результатов")
                all_results.extend(results)
            
            # 2. Если результатов мало, пробуем HTML поиск
            if len(all_results) < max_results:
                logger.info(f"🔍 Дополнительный поиск через DuckDuckGo HTML: {query}")
                html_results = self._search_simple(query, max_results - len(all_results))
                if html_results:
                    logger.info(f"✅ DuckDuckGo HTML вернул {len(html_results)} результатов")
                    all_results.extend(html_results)
            
            # 3. Пробуем Wikipedia для справочной информации (всегда, даже если есть другие результаты)
            logger.info(f"🔍 Поиск в Wikipedia: {query}")
            wiki_result = self.search_wikipedia(query)
            if wiki_result:
                extract = wiki_result.get("extract", "")
                if extract and len(extract) > 20:  # Только если есть содержательный текст
                    logger.info(f"✅ Wikipedia вернул результат: {wiki_result.get('title', '')}")
                    all_results.append({
                        "title": wiki_result.get("title", ""),
                        "snippet": extract[:500] + "..." if len(extract) > 500 else extract,
                        "url": wiki_result.get("url", ""),
                        "source": "wikipedia"
                    })
            
            logger.info(f"Всего найдено результатов: {len(all_results)}")
            return all_results[:max_results]
        except Exception as e:
            logger.warning(f"Ошибка при поиске в интернете: {e}", exc_info=True)
            return []
    
    def _search_duckduckgo(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Поиск через DuckDuckGo Instant Answer API."""
        try:
            url = f"https://api.duckduckgo.com/?q={quote(query)}&format=json&no_html=1&skip_disambig=1"
            logger.debug(f"Запрос к DuckDuckGo API: {url}")
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
            logger.debug(f"DuckDuckGo API ответ: Abstract={bool(data.get('Abstract'))}, Definition={bool(data.get('Definition'))}, RelatedTopics={len(data.get('RelatedTopics', []))}")
            
            results = []
            
            # Используем Abstract (краткое описание)
            if data.get("Abstract"):
                abstract_text = data.get("AbstractText", "")
                abstract = data.get("Abstract", "")
                if abstract or abstract_text:
                    results.append({
                        "title": abstract_text or "Краткое описание",
                        "snippet": abstract or abstract_text,
                        "url": data.get("AbstractURL", ""),
                        "source": "duckduckgo_abstract"
                    })
                    logger.debug(f"Добавлен Abstract результат")
            
            # Используем Definition (определение)
            if data.get("Definition"):
                definition = data.get("Definition", "")
                if definition:
                    results.append({
                        "title": f"Определение: {definition[:50]}...",
                        "snippet": definition,
                        "url": data.get("DefinitionURL", ""),
                        "source": "duckduckgo_definition"
                    })
                    logger.debug(f"Добавлен Definition результат")
            
            # Используем RelatedTopics (связанные темы)
            related_topics = data.get("RelatedTopics", [])
            logger.debug(f"Найдено RelatedTopics: {len(related_topics)}")
            for topic in related_topics[:max_results]:
                if isinstance(topic, dict) and "Text" in topic:
                    text = topic.get("Text", "")
                    if text:
                        results.append({
                            "title": text.split(" - ")[0] if " - " in text else text[:50],
                            "snippet": text,
                            "url": topic.get("FirstURL", ""),
                            "source": "duckduckgo_related"
                        })
                        logger.debug(f"Добавлен RelatedTopic результат")
            
            logger.debug(f"DuckDuckGo API вернул {len(results)} результатов")
            return results[:max_results]
        except Exception as e:
            logger.warning(f"Ошибка DuckDuckGo API поиска: {e}", exc_info=True)
            return []
    
    def _search_simple(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        """Простой поиск через парсинг результатов поиска."""
        try:
            # Используем DuckDuckGo HTML поиск
            url = f"https://html.duckduckgo.com/html/?q={quote(query)}"
            logger.debug(f"Запрос к DuckDuckGo HTML: {url}")
            response = self.session.get(url, timeout=15)
            response.raise_for_status()
            logger.debug(f"Получен HTML ответ, размер: {len(response.text)} байт")
            
            soup = BeautifulSoup(response.text, 'html.parser')
            results = []
            
            # Пробуем разные селекторы для результатов
            result_selectors = [
                ('div', {'class': 'result'}),
                ('div', {'class': 'web-result'}),
                ('div', {'class': lambda x: x and 'result' in str(x).lower()}),
                ('div', {'id': lambda x: x and 'r' in str(x)}),
            ]
            
            found_results = False
            for tag, selector in result_selectors:
                if found_results and len(results) >= max_results:
                    break
                    
                result_divs = soup.find_all(tag, selector)
                logger.debug(f"Найдено элементов с селектором {selector}: {len(result_divs)}")
                
                for result in result_divs[:max_results]:
                    # Ищем заголовок разными способами
                    title_elem = None
                    for selector_title in [
                        ('a', {'class': 'result__a'}),
                        ('a', {'class': 'web-result__a'}),
                        ('h2', {}),
                        ('h3', {}),
                        ('a', {'href': True}),
                    ]:
                        title_elem = result.find(selector_title[0], selector_title[1])
                        if title_elem:
                            break
                    
                    # Ищем описание
                    snippet_elem = None
                    for selector_snippet in [
                        ('a', {'class': 'result__snippet'}),
                        ('div', {'class': 'result__snippet'}),
                        ('div', {'class': 'result__body'}),
                        ('p', {}),
                        ('span', {}),
                    ]:
                        snippet_elem = result.find(selector_snippet[0], selector_snippet[1])
                        if snippet_elem:
                            break
                    
                    if title_elem or snippet_elem:
                        title = title_elem.get_text(strip=True) if title_elem else ""
                        url_link = title_elem.get('href', '') if title_elem and title_elem.name == 'a' else ""
                        snippet = snippet_elem.get_text(strip=True) if snippet_elem else ""
                        
                        # Очищаем URL от редиректов DuckDuckGo
                        if url_link.startswith('/l/?kh='):
                            # Извлекаем реальный URL из параметра
                            try:
                                from urllib.parse import parse_qs, urlparse
                                parsed = urlparse(url_link)
                                params = parse_qs(parsed.query)
                                if 'uddg' in params:
                                    url_link = params['uddg'][0]
                            except:
                                pass
                        
                        if title or snippet:
                            results.append({
                                "title": title or "Результат поиска",
                                "snippet": snippet or title or "Описание недоступно",
                                "url": url_link,
                                "source": "duckduckgo_html"
                            })
                            found_results = True
                            logger.debug(f"Добавлен HTML результат: {title[:50] if title else 'без заголовка'}")
            
            logger.info(f"HTML поиск вернул {len(results)} результатов")
            return results[:max_results]
        except Exception as e:
            logger.warning(f"Ошибка HTML поиска: {e}", exc_info=True)
            return []
    
    def search_wikipedia(self, query: str) -> dict[str, Any] | None:
        """
        Ищет информацию в Wikipedia.
        
        Args:
            query: Поисковый запрос
        
        Returns:
            Словарь с информацией из Wikipedia или None
        """
        if not self.enabled:
            return None
        
        try:
            # Очищаем запрос от лишних слов для лучшего поиска
            clean_query = query.lower().strip()
            # Убираем вопросительные слова
            question_words = ["что такое", "что это", "кто такой", "кто это", "как", "почему", "зачем"]
            for word in question_words:
                if clean_query.startswith(word):
                    clean_query = clean_query[len(word):].strip()
                    break
            
            # Пробуем прямой поиск статьи
            search_url = f"https://ru.wikipedia.org/api/rest_v1/page/summary/{quote(clean_query)}"
            logger.debug(f"Wikipedia прямой поиск: {search_url}")
            response = self.session.get(search_url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                extract = data.get("extract", "")
                if extract and len(extract) > 20:
                    logger.debug(f"Wikipedia найден прямой результат: {data.get('title', '')}")
                    return {
                        "title": data.get("title", ""),
                        "extract": extract,
                        "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                        "source": "wikipedia"
                    }
            
            # Пробуем найти через поиск
            logger.debug(f"Wikipedia поиск через API: {clean_query}")
            search_url = f"https://ru.wikipedia.org/api/rest_v1/page/search/{quote(clean_query)}"
            response = self.session.get(search_url, timeout=10)
            if response.status_code == 200:
                results = response.json()
                pages = results.get("pages", [])
                logger.debug(f"Wikipedia поиск вернул {len(pages)} страниц")
                if pages:
                    first_result = pages[0]
                    key = first_result.get("key", "")
                    if key:
                        # Получаем полную статью
                        page_url = f"https://ru.wikipedia.org/api/rest_v1/page/summary/{quote(key)}"
                        logger.debug(f"Wikipedia получение статьи: {page_url}")
                        page_response = self.session.get(page_url, timeout=10)
                        if page_response.status_code == 200:
                            data = page_response.json()
                            extract = data.get("extract", "")
                            if extract and len(extract) > 20:
                                logger.debug(f"Wikipedia найден результат через поиск: {data.get('title', '')}")
                                return {
                                    "title": data.get("title", ""),
                                    "extract": extract,
                                    "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
                                    "source": "wikipedia"
                                }
        except Exception as e:
            logger.warning(f"Ошибка поиска в Wikipedia: {e}", exc_info=True)
        
        return None
    
    def extract_text_from_url(self, url: str, max_length: int = 1000) -> str:
        """
        Извлекает текст со страницы.
        
        Args:
            url: URL страницы
            max_length: Максимальная длина текста
        
        Returns:
            Извлеченный текст
        """
        if not self.enabled:
            return ""
        
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Удаляем скрипты и стили
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Извлекаем текст
            text = soup.get_text()
            
            # Очищаем текст
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            # Ограничиваем длину
            if len(text) > max_length:
                text = text[:max_length] + "..."
            
            return text
        except Exception as e:
            logger.debug(f"Ошибка извлечения текста с {url}: {e}")
            return ""
    
    def format_search_results(self, results: list[dict[str, Any]], max_length: int = 500) -> str:
        """
        Форматирует результаты поиска в текст для использования в контексте.
        
        Args:
            results: Список результатов поиска
            max_length: Максимальная длина итогового текста
        
        Returns:
            Отформатированный текст
        """
        if not results:
            return ""
        
        formatted = []
        current_length = 0
        
        for i, result in enumerate(results, 1):
            title = result.get("title", "")
            snippet = result.get("snippet", "")
            
            # Формируем текст результата
            result_text = f"{title}. {snippet}" if title else snippet
            
            # Проверяем длину
            if current_length + len(result_text) > max_length:
                break
            
            formatted.append(result_text)
            current_length += len(result_text)
        
        return "\n\n".join(formatted)


def create_web_searcher(enabled: bool = True) -> WebSearcher:
    """
    Создает экземпляр WebSearcher.
    
    Args:
        enabled: Включен ли веб-поиск
    
    Returns:
        Экземпляр WebSearcher
    """
    return WebSearcher(enabled=enabled)

