from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from src.prompts import MENU_ANSWER_PROMPT
from src.state import MenuState


def format_menu(menu: list, menu_error: str) -> str:
    """Turn the fetched menu into the text the prompt shows. Prices are printed as remy_api sent them."""
    if menu_error:
        return "The menu cannot be checked right now."
    if not menu:
        return "There are no dishes available right now."

    lines = []
    for group in menu:
        lines.append(f"{group['menu']}:")
        for dish in group["dishes"]:
            line = f"- {dish['name']}: {format(dish['price'], 'f')}"
            if dish.get("description"):
                line += f" ({dish['description']})"
            lines.append(line)
    return "\n".join(lines)


async def answer_menu_node(state: MenuState) -> dict:
    """Answer the customer's menu question from the menu `fetch_menu` just read."""
    current = state.get("current_message")
    question = getattr(current, "content", current) or ""
    if not str(question).strip():
        question = state["messages"][-1].content

    prompt = PromptTemplate(template=MENU_ANSWER_PROMPT, input_variables=["menu", "question"])
    llm = ChatOpenAI(model="gpt-6-luna")
    menu_text = format_menu(state.get("menu", []), state.get("menu_error", ""))
    answer = await (prompt | llm).ainvoke({"menu": menu_text, "question": str(question)})

    return {"messages": [answer], "current_flow": "menu"}
