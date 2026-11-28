# 変更履歴 / Changelog

このプロジェクトの主な変更を記録します。
All notable changes to this project are recorded here.

## 2026-11-28

### 直した不具合（Parts Mixer）

- **「目ON 口OFF」と「目OFF 口ON」の絵が、入れ替わっていた**のを直した。プレビューの枠と、保存されるファイル（`_eyeON_mouthOFF.png`・`_eyeOFF_mouthON.png`）の両方です。最初の公開版からの不具合でした。**直す前に保存したファイルは、この 2 枚の中身が、名前と逆になっています。**
- 位置合わせのあとの、目ソース・口ソースの初期値を、README のプロンプトで作る表情シートに合わせた（目ソース = 左下、口ソース = 右上）。前は逆でした。
- この 2 つを見張るテスト（`tests/test_parts_mixer.py`）を足した。

Fixed in Parts Mixer: the "eyes ON / mouth OFF" and "eyes OFF / mouth ON" images were swapped, both in the preview and in the saved files (`_eyeON_mouthOFF.png`, `_eyeOFF_mouthON.png`); files saved before this fix have those two swapped. The default eye and mouth sources now match the expression sheet made with the prompt in the README (eyes: bottom left, mouth: top right). Added tests for both.

### そのほか

- 依存パッケージを更新（PySide6 6.10.1 → 6.12.0、NumPy 2.4.1 → 2.5.5。OpenCV は 4.13 のまま）。既知の脆弱性は、更新の前もあとも ありません。
- 動作の確かめ（`tests/test_smoke.py`）を足した。位置合わせ・画像の読み書き・4 つのツールの窓を、画面を出さずに確かめます。
- GitHub Actions での自動検査（Windows・Linux。依存パッケージの既知の脆弱性の検査を含む）と、Dependabot の設定を足した。
- セキュリティポリシー、サポート、開発への参加の案内、Issue と Pull Request のテンプレートを足した。

Updated dependencies (PySide6 6.12.0, NumPy 2.5.5; OpenCV stays on 4.13), added smoke tests, CI on Windows and Linux with a vulnerability check, Dependabot, and the security, support and contributing guides with issue and pull request templates.

## 2026-02-08

- 位置合わせで生じた端の空白を、保存のときに自動でトリミングする機能を追加（`mask_composer.py`・`parts_mixer.py`・`simple_aligner_app.py`）。
- 位置合わせのスコアと成功率の表示、スコアの低い画像をやり直す導線、ツールの設定の自動保存を追加。

Added auto-trimming of alignment borders when saving, alignment status with scores, a re-tuning flow for low-score images, and saved tool settings.

## 2026-01-31

- 最初の公開版。 / First public release.
