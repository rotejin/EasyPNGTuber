# セキュリティポリシー / Security Policy

## 対象のバージョン

`master` ブランチを対象に修正します。

## 脆弱性の報告

**脆弱性の詳しい内容を、公開の Issue に書かないでください。**

このリポジトリの **Security** タブ → **Report a vulnerability** から、非公開で報告してください（GitHub の Private vulnerability reporting）。

この方法が使えない場合は、作者の X（[@rotejin](https://x.com/rotejin)）に DM で連絡してください。

書いてほしいこと:

- 影響のあるファイルや機能
- 再現の手順
- 期待した動作と、実際の動作
- OS と、Python のバージョン
- 安全に共有できるなら、再現に使う画像

## このツールの仕組み（安全面）

- **ネットワーク通信をしません。** 4 つのツール（`parts_mixer.py`・`grid_tiler.py`・`mask_composer.py`・`simple_aligner_app.py`）は、どれも手元の PC の中だけで動きます。
- 読むのは、自分で選んだ（ドラッグ＆ドロップした）画像だけです。書くのは、自分で選んだ保存先の画像だけです。
- ほかのプログラムを起動しません。画像のファイルに入っているプログラムを実行することもありません。
- 保存する設定は、前回開いたフォルダと画面の設定だけです（Qt の `QSettings`。Windows ではレジストリの `HKEY_CURRENT_USER\Software\EasyPNGTuber`、macOS・Linux ではユーザーの設定フォルダ）。
- 表情差分を描かせる画像生成 AI（Google AI Studio など）は、このツールからは呼び出しません。自分でブラウザから使い、その利用規約に従います。
- 使っているパッケージは PySide6・OpenCV・NumPy です。バージョンは `uv.lock` で固定し、GitHub Actions で、既知の脆弱性がないかを調べています。

## English

Please do not post vulnerability details in public issues. Use **Security → Report a vulnerability** (GitHub private vulnerability reporting) in this repository. If that is not possible, send a direct message to [@rotejin](https://x.com/rotejin) on X.

The tools make no network connections and start no other programs. They read only the images you choose and write only the images you save. The only settings they store are the last folder and UI options, through Qt `QSettings` (on Windows, the registry key `HKEY_CURRENT_USER\Software\EasyPNGTuber`). The image-generation AI used to make expression sheets is not called by these tools. Dependencies (PySide6, OpenCV, NumPy) are pinned in `uv.lock` and checked for known vulnerabilities in CI.
