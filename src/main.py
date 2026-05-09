import asyncio

from src.config import settings
from src.agent import VacancyClassificationAgent


async def main() -> None:
    categories = ["web-developer", "ux/ui-designer", "3d-artist", "project-manager"]
    agent = VacancyClassificationAgent(model_name=settings.model_name, categories=categories)
    description = input("Job description: ")
    result = await agent.classify(description)
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
