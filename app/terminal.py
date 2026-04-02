from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich import print as rprint

from app.core.rag import retrieve
from app.core.llm import get_answer
from app.core.session import get_history, add_turn, clear_session

console = Console()
SESSION_ID = "terminal"


def chat(user_input: str) -> str:
    """
    Single function that takes input, returns answer.
    WhatsApp calls this same logic — just with a different session_id.
    """
    context = retrieve(user_input)
    history = get_history(SESSION_ID)
    answer = get_answer(user_input, context, history)
    add_turn(SESSION_ID, user_input, answer)
    return answer


def run():
    console.print(Panel.fit(
        "[bold green]Athlete Reimbursement Bot[/bold green]\n"
        "[dim]Ask anything about expenses, reimbursements, or policies.[/dim]\n"
        "[dim]Type 'reset' to clear history, 'quit' to exit.[/dim]",
        border_style="green"
    ))

    while True:
        try:
            user_input = console.input("\n[bold cyan]You:[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            console.print("[dim]Goodbye.[/dim]")
            break

        if user_input.lower() == "reset":
            clear_session(SESSION_ID)
            console.print("[dim]Conversation cleared.[/dim]")
            continue

        with console.status("[dim]Thinking...[/dim]", spinner="dots"):
            answer = chat(user_input)

        console.print("\n[bold yellow]Bot:[/bold yellow]")
        console.print(Markdown(answer))


if __name__ == "__main__":
    run()