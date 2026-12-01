import sys
from pathlib import Path

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
AVATAR_PATH = BASE_DIR / "nemo_avatar.png"


# ============================================================
# COLORS
# ============================================================

BACKGROUND = "#120F18"
PANEL = "#1A1622"
PANEL_LIGHT = "#211C2B"
PURPLE = "#9B7EDE"
PURPLE_LIGHT = "#BDA7F5"
TEXT = "#F5F1FA"
TEXT_MUTED = "#A9A1B5"
USER_BUBBLE = "#302746"
NEMO_BUBBLE = "#211C2B"
BORDER = "#332B40"
ONLINE = "#7ED6A5"


# ============================================================
# CHAT BUBBLE
# ============================================================

class ChatBubble(QFrame):

    def __init__(self, text, sender="NEMO", parent=None):

        super().__init__(parent)

        self.sender = sender

        self.setObjectName(
            "userBubble" if sender == "You" else "nemoBubble"
        )

        self.setStyleSheet(
            f"""
            QFrame#userBubble {{
                background-color: {USER_BUBBLE};
                border: 1px solid {BORDER};
                border-radius: 16px;
            }}

            QFrame#nemoBubble {{
                background-color: {NEMO_BUBBLE};
                border: 1px solid {BORDER};
                border-radius: 16px;
            }}
            """
        )

        layout = QVBoxLayout(self)

        layout.setContentsMargins(
            16,
            12,
            16,
            12,
        )

        layout.setSpacing(5)

        sender_label = QLabel(sender)

        sender_label.setFont(
            QFont("Segoe UI", 9, QFont.Weight.Bold)
        )

        sender_label.setStyleSheet(
            f"color: {PURPLE_LIGHT};"
        )

        message_label = QLabel(text)

        message_label.setWordWrap(True)

        message_label.setFont(
            QFont("Segoe UI", 11)
        )

        message_label.setStyleSheet(
            f"color: {TEXT};"
        )

        layout.addWidget(sender_label)
        layout.addWidget(message_label)


# ============================================================
# MAIN WINDOW
# ============================================================

class NemoWindow(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "NEMO — Naturally Embodied Multimodal Operator"
        )

        self.resize(
            1250,
            800,
        )

        self.setMinimumSize(
            1000,
            650,
        )

        self.setup_ui()


    # ========================================================
    # UI SETUP
    # ========================================================

    def setup_ui(self):

        central = QWidget()

        self.setCentralWidget(
            central
        )

        main_layout = QHBoxLayout(
            central
        )

        main_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        main_layout.setSpacing(0)

        # ----------------------------------------------------
        # SIDEBAR
        # ----------------------------------------------------

        sidebar = self.create_sidebar()

        main_layout.addWidget(
            sidebar
        )

        # ----------------------------------------------------
        # MAIN CONTENT
        # ----------------------------------------------------

        content = self.create_main_content()

        main_layout.addWidget(
            content,
            1,
        )


    # ========================================================
    # SIDEBAR
    # ========================================================

    def create_sidebar(self):

        sidebar = QFrame()

        sidebar.setFixedWidth(
            250
        )

        sidebar.setStyleSheet(
            f"""
            QFrame {{
                background-color: {PANEL};
                border-right: 1px solid {BORDER};
            }}
            """
        )

        layout = QVBoxLayout(
            sidebar
        )

        layout.setContentsMargins(
            20,
            25,
            20,
            20,
        )

        layout.setSpacing(12)

        # ----------------------------------------------------
        # BRAND
        # ----------------------------------------------------

        brand = QLabel("NEMO")

        brand.setFont(
            QFont(
                "Segoe UI",
                25,
                QFont.Weight.Bold,
            )
        )

        brand.setStyleSheet(
            f"color: {TEXT};"
        )

        subtitle = QLabel(
            "Naturally Embodied\n"
            "Multimodal Operator"
        )

        subtitle.setFont(
            QFont(
                "Segoe UI",
                9,
            )
        )

        subtitle.setStyleSheet(
            f"color: {TEXT_MUTED};"
        )

        layout.addWidget(
            brand
        )

        layout.addWidget(
            subtitle
        )

        # ----------------------------------------------------
        # ONLINE STATUS
        # ----------------------------------------------------

        status_frame = QFrame()

        status_frame.setStyleSheet(
            f"""
            QFrame {{
                background-color: {PANEL_LIGHT};
                border: 1px solid {BORDER};
                border-radius: 10px;
            }}
            """
        )

        status_layout = QHBoxLayout(
            status_frame
        )

        status_layout.setContentsMargins(
            12,
            8,
            12,
            8,
        )

        status_dot = QLabel("●")

        status_dot.setStyleSheet(
            f"color: {ONLINE};"
        )

        status_text = QLabel(
            "NEMO is online"
        )

        status_text.setFont(
            QFont(
                "Segoe UI",
                9,
                QFont.Weight.Bold,
            )
        )

        status_text.setStyleSheet(
            f"color: {TEXT};"
        )

        status_layout.addWidget(
            status_dot
        )

        status_layout.addWidget(
            status_text
        )

        status_layout.addStretch()

        layout.addWidget(
            status_frame
        )

        layout.addSpacing(
            20
        )

        # ----------------------------------------------------
        # NAVIGATION
        # ----------------------------------------------------

        section_label = QLabel(
            "ASSISTANT"
        )

        section_label.setFont(
            QFont(
                "Segoe UI",
                8,
                QFont.Weight.Bold,
            )
        )

        section_label.setStyleSheet(
            f"color: {TEXT_MUTED};"
        )

        layout.addWidget(
            section_label
        )

        layout.addWidget(
            self.create_sidebar_button(
                "💬  Conversation"
            )
        )

        layout.addWidget(
            self.create_sidebar_button(
                "📝  Notes"
            )
        )

        layout.addWidget(
            self.create_sidebar_button(
                "⏰  Reminders"
            )
        )

        layout.addWidget(
            self.create_sidebar_button(
                "🧠  Memory"
            )
        )

        layout.addStretch()

        # ----------------------------------------------------
        # FOOTER
        # ----------------------------------------------------

        version = QLabel(
            "NEMO V0\n"
            "Local AI Assistant"
        )

        version.setFont(
            QFont(
                "Segoe UI",
                8,
            )
        )

        version.setStyleSheet(
            f"color: {TEXT_MUTED};"
        )

        layout.addWidget(
            version
        )

        return sidebar


    # ========================================================
    # SIDEBAR BUTTON
    # ========================================================

    def create_sidebar_button(self, text):

        button = QPushButton(
            text
        )

        button.setMinimumHeight(
            45
        )

        button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )

        button.setFont(
            QFont(
                "Segoe UI",
                10,
            )
        )

        button.setStyleSheet(
            f"""
            QPushButton {{
                text-align: left;
                padding-left: 14px;
                border: none;
                border-radius: 10px;
                background-color: transparent;
                color: {TEXT_MUTED};
            }}

            QPushButton:hover {{
                background-color: {PANEL_LIGHT};
                color: {TEXT};
            }}

            QPushButton:pressed {{
                background-color: {USER_BUBBLE};
                color: {TEXT};
            }}
            """
        )

        return button


    # ========================================================
    # MAIN CONTENT
    # ========================================================

    def create_main_content(self):

        content = QFrame()

        content.setStyleSheet(
            f"""
            QFrame {{
                background-color: {BACKGROUND};
            }}
            """
        )

        layout = QVBoxLayout(
            content
        )

        layout.setContentsMargins(
            30,
            25,
            30,
            25,
        )

        layout.setSpacing(
            18
        )

        # ----------------------------------------------------
        # HEADER
        # ----------------------------------------------------

        header = QHBoxLayout()

        title = QLabel(
            "NEMO"
        )

        title.setFont(
            QFont(
                "Segoe UI",
                20,
                QFont.Weight.Bold,
            )
        )

        title.setStyleSheet(
            f"color: {TEXT};"
        )

        header.addWidget(
            title
        )

        header.addStretch()

        header_status = QLabel(
            "LOCAL • PRIVATE"
        )

        header_status.setFont(
            QFont(
                "Segoe UI",
                8,
                QFont.Weight.Bold,
            )
        )

        header_status.setStyleSheet(
            f"""
            color: {PURPLE_LIGHT};
            background-color: {PANEL_LIGHT};
            padding: 7px 12px;
            border-radius: 8px;
            """
        )

        header.addWidget(
            header_status
        )

        layout.addLayout(
            header
        )

        # ----------------------------------------------------
        # AVATAR AREA
        # ----------------------------------------------------

        avatar_frame = QFrame()

        avatar_frame.setMinimumHeight(
            310
        )

        avatar_frame.setStyleSheet(
            f"""
            QFrame {{
                background-color: {PANEL};
                border: 1px solid {BORDER};
                border-radius: 20px;
            }}
            """
        )

        avatar_layout = QVBoxLayout(
            avatar_frame
        )

        avatar_layout.setContentsMargins(
            20,
            20,
            20,
            20,
        )

        avatar_layout.setSpacing(
            8
        )

        avatar = QLabel()

        avatar.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        if AVATAR_PATH.exists():

            pixmap = QPixmap(
                str(AVATAR_PATH)
            )

            if not pixmap.isNull():

                scaled = pixmap.scaled(
                    QSize(
                        330,
                        250,
                    ),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )

                avatar.setPixmap(
                    scaled
                )

        else:

            avatar.setText(
                "🐹"
            )

            avatar.setFont(
                QFont(
                    "Segoe UI Emoji",
                    100,
                )
            )

        avatar_layout.addWidget(
            avatar,
            1,
        )

        avatar_status = QLabel(
            "Ready to assist"
        )

        avatar_status.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        avatar_status.setFont(
            QFont(
                "Segoe UI",
                10,
            )
        )

        avatar_status.setStyleSheet(
            f"color: {TEXT_MUTED};"
        )

        avatar_layout.addWidget(
            avatar_status
        )

        layout.addWidget(
            avatar_frame
        )

        # ----------------------------------------------------
        # CONVERSATION
        # ----------------------------------------------------

        self.chat_scroll = QScrollArea()

        self.chat_scroll.setWidgetResizable(
            True
        )

        self.chat_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        self.chat_scroll.setStyleSheet(
            """
            QScrollArea {
                border: none;
                background: transparent;
            }

            QScrollBar:vertical {
                width: 8px;
                background: transparent;
            }

            QScrollBar::handle:vertical {
                background: #332B40;
                border-radius: 4px;
            }
            """
        )

        self.chat_container = QWidget()

        self.chat_layout = QVBoxLayout(
            self.chat_container
        )

        self.chat_layout.setContentsMargins(
            5,
            5,
            5,
            5,
        )

        self.chat_layout.setSpacing(
            10
        )

        self.chat_layout.addStretch()

        self.chat_scroll.setWidget(
            self.chat_container
        )

        layout.addWidget(
            self.chat_scroll,
            1,
        )

        # ----------------------------------------------------
        # INPUT AREA
        # ----------------------------------------------------

        input_frame = QFrame()

        input_frame.setStyleSheet(
            f"""
            QFrame {{
                background-color: {PANEL};
                border: 1px solid {BORDER};
                border-radius: 14px;
            }}
            """
        )

        input_layout = QHBoxLayout(
            input_frame
        )

        input_layout.setContentsMargins(
            10,
            8,
            10,
            8,
        )

        self.input_box = QLineEdit()

        self.input_box.setPlaceholderText(
            "Talk to NEMO..."
        )

        self.input_box.setMinimumHeight(
            42
        )

        self.input_box.setFont(
            QFont(
                "Segoe UI",
                10,
            )
        )

        self.input_box.setStyleSheet(
            f"""
            QLineEdit {{
                background: transparent;
                border: none;
                color: {TEXT};
                padding: 8px;
            }}

            QLineEdit:focus {{
                border: none;
            }}
            """
        )

        self.input_box.returnPressed.connect(
            self.send_message
        )

        input_layout.addWidget(
            self.input_box,
            1,
        )

        # ----------------------------------------------------
        # MICROPHONE BUTTON
        # ----------------------------------------------------

        mic_button = QPushButton(
            "🎙️"
        )

        mic_button.setFixedSize(
            45,
            42,
        )

        mic_button.setToolTip(
            "Talk to NEMO"
        )

        mic_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )

        mic_button.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {PANEL_LIGHT};
                border: none;
                border-radius: 10px;
                font-size: 18px;
            }}

            QPushButton:hover {{
                background-color: {USER_BUBBLE};
            }}
            """
        )

        input_layout.addWidget(
            mic_button
        )

        # ----------------------------------------------------
        # SEND BUTTON
        # ----------------------------------------------------

        send_button = QPushButton(
            "Send"
        )

        send_button.setFixedSize(
            70,
            42,
        )

        send_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )

        send_button.setFont(
            QFont(
                "Segoe UI",
                9,
                QFont.Weight.Bold,
            )
        )

        send_button.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {PURPLE};
                border: none;
                border-radius: 10px;
                color: white;
            }}

            QPushButton:hover {{
                background-color: {PURPLE_LIGHT};
            }}

            QPushButton:pressed {{
                background-color: #8063C2;
            }}
            """
        )

        send_button.clicked.connect(
            self.send_message
        )

        input_layout.addWidget(
            send_button
        )

        layout.addWidget(
            input_frame
        )

        return content


    # ========================================================
    # SEND MESSAGE
    # ========================================================

    def send_message(self):

        text = self.input_box.text().strip()

        if not text:
            return

        self.add_message(
            text,
            "You",
        )

        self.input_box.clear()

        # ----------------------------------------------------
        # TEMPORARY UI TEST RESPONSE
        #
        # This will be replaced with the real NEMO core.
        # ----------------------------------------------------

        self.add_message(
            "I'm online and ready. "
            "My voice, memory, notes, and reminders "
            "will connect here.",
            "NEMO",
        )


    # ========================================================
    # ADD MESSAGE
    # ========================================================

    def add_message(self, text, sender):

        bubble = ChatBubble(
            text,
            sender,
        )

        row = QHBoxLayout()

        row.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        if sender == "You":

            row.addStretch()

            row.addWidget(
                bubble,
                0,
            )

        else:

            row.addWidget(
                bubble,
                0,
            )

            row.addStretch()

        self.chat_layout.insertLayout(
            self.chat_layout.count() - 1,
            row,
        )

        # Scroll to bottom
        self.chat_scroll.verticalScrollBar().setValue(
            self.chat_scroll.verticalScrollBar().maximum()
        )


# ============================================================
# APPLICATION
# ============================================================

def main():

    app = QApplication(
        sys.argv
    )

    app.setStyle(
        "Fusion"
    )

    window = NemoWindow()

    window.show()

    sys.exit(
        app.exec()
    )


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()