"""Auto-growing multiline prompt composer for the Textual TUI."""

from __future__ import annotations

from collections.abc import Callable

from textual import events
from textual.message import Message
from textual.widgets import TextArea


class TuiComposer(TextArea):
    """Chat prompt that submits on Enter and inserts newlines with Ctrl+J.

    TextArea already grows with its content when styled with ``height: auto``;
    the application CSS bounds that growth and resets it after submission.
    """

    class Submitted(Message):
        """Posted when the user presses Enter in the composer."""

        def __init__(self, composer: TuiComposer, value: str) -> None:
            super().__init__()
            self.composer = composer
            self.value = value

        @property
        def control(self) -> TuiComposer:
            """The composer that sent the message."""
            return self.composer

    def __init__(
        self,
        *,
        placeholder: str = "",
        id: str | None = None,
        key_interceptor: Callable[[str], bool] | None = None,
    ) -> None:
        super().__init__(
            placeholder=placeholder,
            id=id,
            soft_wrap=True,
            show_line_numbers=False,
            tab_behavior="focus",
        )
        self._key_interceptor = key_interceptor

    @property
    def value(self) -> str:
        """Current composer text, matching the former Input API."""
        return self.text

    @value.setter
    def value(self, text: str) -> None:
        self.load_text(text)

    async def _on_key(self, event: events.Key) -> None:
        if self._key_interceptor is not None and self._key_interceptor(event.key):
            event.stop()
            event.prevent_default()
            return
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self, self.text))
            return
        if event.key in {"ctrl+j", "shift+enter"}:
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        await super()._on_key(event)


__all__ = ["TuiComposer"]
