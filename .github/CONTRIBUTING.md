# 開発への参加 / Contributing

> English follows the Japanese.

不具合の報告や改善の提案を歓迎します。個人で作っているプロジェクトのため、返事や取り込みは できる範囲で行います。

## Issue

- 不具合・要望は、[Issue のテンプレート](https://github.com/rotejin/EasyPNGTuber/issues/new/choose) から書いてください（書いてほしいことは [SUPPORT.md](SUPPORT.md)）。
- 脆弱性は公開の Issue に書かず、[SECURITY.md](SECURITY.md) の方法で報告してください。

## Pull Request

大きな変更は、先に Issue で相談してください。小さな修正（誤字、文書の改善、明らかな不具合の修正）はそのまま送ってかまいません。

送る前に確かめてほしいこと:

- `uv sync` のあと、`uv run python -m unittest discover -s tests -v` が全部 ok になる（画面は出ません）。
- 画面や動きを変えたら、変えたツールを実際に起動して、サンプル（`sample/tomari_sample.png`）で確かめる。
- 依存パッケージを変えたら、`pyproject.toml` と `uv.lock` の両方を送る（`uv lock`）。
- 文書を変えたら、`README.md` と `README_EN.md` の両方をそろえる。英語が難しければ、日本語だけで送ってもかまいません。

## 画像について

- 不具合の説明のために画像やスクリーンショットを添えるのはかまいません。他人のキャラクターや、使ってよいか分からない画像は含めないでください。
- `sample/` の画像を変える Pull Request は、受け付けていません。サンプルは MIT License の対象外です（[ASSETS.md](../ASSETS.md)）。

## ライセンス

送ってもらったコード・文書は、このリポジトリと同じ [MIT License](../LICENSE) で公開されます。

---

## English

Bug reports and suggestions are welcome. This is a personal project, so replies and merges are best-effort.

### Issues

- Use the [issue templates](https://github.com/rotejin/EasyPNGTuber/issues/new/choose) for bugs and feature requests ([SUPPORT.md](SUPPORT.md) lists what to include).
- Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md), not in public issues.

### Pull requests

Please open an issue first for larger changes. Small fixes (typos, documentation, obvious bugs) can be sent directly.

Before sending:

- After `uv sync`, `uv run python -m unittest discover -s tests -v` reports all ok (no window is shown).
- If you changed the UI or behaviour, start the tool you changed and try it with the sample (`sample/tomari_sample.png`).
- If you changed dependencies, send both `pyproject.toml` and `uv.lock` (`uv lock`).
- Documentation changes keep `README.md` and `README_EN.md` in step. If you cannot write Japanese, English only is fine.

### Images

- Images and screenshots that explain a bug are fine. Do not include other people's characters or images you may not share.
- Pull requests that change the images in `sample/` are not accepted. The sample is not covered by the MIT License ([ASSETS.md](../ASSETS.md)).

### License

Code and documents you contribute are published under the same [MIT License](../LICENSE) as this repository.
