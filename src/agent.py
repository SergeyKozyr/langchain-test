from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langgraph.constants import END
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.config import settings
from src.schemas import State, JobTypeResponse, ConfidenceScoresResponse, ClassificationResult
from src.schemas import CategoryResponse, SearchTypeResponse


class VacancyClassificationAgent:
    """Асинхронный агент для классификации вакансий и услуг"""

    def __init__(self, model_name: str, categories: list[str], temperature: float = 0.1):
        """Инициализация агента"""

        self.llm = ChatOllama(model=model_name, base_url=settings.model_url, temperature=temperature)
        self.workflow = self._create_workflow()
        self.categories = categories

    def _create_workflow(self) -> CompiledStateGraph[State]:
        """Создает рабочий процесс агента на основе LangGraph"""

        workflow = StateGraph(State)

        # Добавляем узлы в граф
        workflow.add_node("job_type_classification", self._classify_job_type)
        workflow.add_node("category_classification", self._classify_category)
        workflow.add_node("search_type_classification", self._classify_search_type)
        workflow.add_node("confidence_calculation", self._calculate_confidence)

        # Определяем последовательность выполнения узлов
        workflow.set_entry_point("job_type_classification")
        workflow.add_edge("job_type_classification", "category_classification")
        workflow.add_edge("category_classification", "search_type_classification")
        workflow.add_edge("search_type_classification", "confidence_calculation")
        workflow.add_edge("confidence_calculation", END)

        return workflow.compile()

    async def _classify_job_type(self, state: State) -> JobTypeResponse:
        """Узел для определения типа работы: проектная или постоянная"""

        prompt = PromptTemplate(
            input_variables=["description"],
            template="""
            Analyze following job description and classify it's work type.

            Description: {description}

            Classify as:
            - "project" - temporary task, project, freelance, one-time work
            - "permanent" - permanent role, staff position, long-term employment
            """,
        )
        message = HumanMessage(content=prompt.format(description=state.description))
        structured_llm = self.llm.with_structured_output(JobTypeResponse)
        return await structured_llm.ainvoke([message])

    async def _classify_category(self, state: State) -> CategoryResponse:
        """Узел для определения категории профессии"""

        categories = "\n".join([f"- {cat}" for cat in self.categories])

        prompt = PromptTemplate(
            input_variables=["description", "categories"],
            template="""
            Analyze job/service description and choose most relevant category from the list.

            Description: {description}

            Available categories:
            {categories}

            Pick exactly one category from the list, that suites the description the best.
            Answer using only category name.
            """,
        )

        message = HumanMessage(content=prompt.format(description=state.description, categories=categories))
        structured_llm = self.llm.with_structured_output(CategoryResponse)
        response = await structured_llm.ainvoke([message])
        category = response["category"]

        # Проверяем, есть ли категория в списке доступных
        if category not in self.categories:
            # Ищем наиболее похожую категорию
            response["category"] = self._find_closest_category(category)

        return response

    async def _classify_search_type(self, state: State) -> SearchTypeResponse:
        """Узел для определения типа поиска"""

        prompt = PromptTemplate(
            input_variables=["description"],
            template="""
            Analyze description and answer what the search is about.

            Description: {description}

            Keep an eye on following key words:
            - "looking for work", "cv", "resume", "want to work" = looking for work
            - "hiring", "job description", "vacancy", "specialist required" = looking for performer
            
            Answer using only search type.
            """,
        )

        message = HumanMessage(content=prompt.format(description=state.description))
        structured_llm = self.llm.with_structured_output(SearchTypeResponse)
        return await structured_llm.ainvoke([message])

    async def _calculate_confidence(self, state: State) -> ConfidenceScoresResponse:
        """Узел для расчета уровня уверенности в классификации"""

        prompt = PromptTemplate(
            input_variables=["description", "job_type", "category", "search_type"],
            template="""
            Calculate classification confidence ranking from 0.0 to 1.0 for each parameter:

            Description: {description}
            Job type: {job_type}
            Category: {category}
            Search type: {search_type}
            """,
        )

        message = HumanMessage(
            content=prompt.format(
                description=state.description,
                job_type=state.job_type,
                category=state.category,
                search_type=state.search_type,
            )
        )
        structured_llm = self.llm.with_structured_output(ConfidenceScoresResponse)
        return await structured_llm.ainvoke([message])

    async def classify(self, description: str) -> ClassificationResult:
        """Основной метод для классификации вакансии/услуги"""

        initial_state = State(description=description)

        # Запускаем рабочий процесс
        result = await self.workflow.ainvoke(initial_state)

        return ClassificationResult(
            job_type=result["job_type"],
            category=result["category"],
            search_type=result["search_type"],
            confidence_scores=result["confidence_scores"],
        )

    def _find_closest_category(self, predicted_category: str) -> str:
        """Находит наиболее похожую категорию из списка доступных"""

        # Простая эвристика поиска по вхождению ключевых слов
        prediction_normalized = predicted_category.lower()

        for category in self.categories:
            category_normalized = category.lower()
            if prediction_normalized in category_normalized or category_normalized in prediction_normalized:
                return category

        # Если ничего не найдено, возвращаем первую категорию как fallback
        return self.categories[0]
