from langgraph.graph import END, START, StateGraph

from src.nodes import NODES
from src.state import MenuState


class MenuGraph:

    def __init__(self):
        workflow = StateGraph(MenuState)

        workflow.add_node("fetch_menu", NODES["fetch_menu"])
        workflow.add_node("answer_menu", NODES["answer_menu"])

        workflow.add_edge(START, "fetch_menu")
        workflow.add_edge("fetch_menu", "answer_menu")
        workflow.add_edge("answer_menu", END)

        self.graph = workflow.compile()


menu_graph = MenuGraph().graph
