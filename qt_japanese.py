"""
Qt の標準の文字（確認の窓の「Yes」「No」、「OK」「Cancel」など）を日本語にする。

ツールの画面は日本語なので、Qt が出す標準のボタンも、OS の言語にかかわらず日本語にそろえる。
訳は PySide6 に入っている Qt の訳（translations/qtbase_ja.qm）を使う。
"""
from typing import Optional

from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
from PySide6.QtWidgets import QApplication


def use_japanese_qt_texts(app: QApplication) -> Optional[QTranslator]:
    """app に Qt の日本語訳を入れる。入れた訳を返す（見つからなければ何もせず None。英語のまま動く）。"""
    translator = QTranslator(app)
    folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if not translator.load(QLocale(QLocale.Language.Japanese, QLocale.Country.Japan), "qtbase", "_", folder):
        return None
    app.installTranslator(translator)
    return translator
