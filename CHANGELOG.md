# 変更履歴 / Changelog

このプロジェクトの主な変更を記録します。
All notable changes to this project are recorded here.

## 未公開 / Unreleased

- 同梱のサンプル画像（妹尾トマリ、`sample/tomari_sample.png`）が MIT License の対象外であることと、その利用条件を [ASSETS.md](ASSETS.md) に書いた。README のライセンスの節を、コードとサンプル画像に分けた。

The bundled sample image (Tomari, `sample/tomari_sample.png`) is not covered by the MIT License; its terms are in ASSETS.md. The license section of the README now separates the code from the sample image.

- **Parts Mixer で、描いた目・口のマスクが、何も言わずに消えることがあった**のを直した。ベース画像を変えると、目と口の両方のマスクと「戻す」の履歴が消えていました。目ソース・口ソースを変えた時と「低スコア候補を自動選択」でも、変えた側が消えていました。今は、どれもマスクと履歴を残します（どのコマも同じ大きさに位置合わせ済みで、目や口の位置は同じです）。
- Parts Mixer・Mask Composer: 処理済みの結果にマスクを描いたあと、「分割＆位置合わせ」をやり直す時は、マスクが消えることを先に確かめるようにした。
- この 2 つを見張るテスト（`tests/test_parts_mixer.py`・`tests/test_mask_composer.py`）を足した。

Fixed in Parts Mixer: changing the base image silently cleared both the eye and mouth masks and their undo history, and changing the eye or mouth source (including "auto-select low-score sources") cleared that mask. The masks and their history are now kept (all pieces are aligned to the same size, so the eyes and mouth stay in the same place). Parts Mixer and Mask Composer now ask before re-running "slice & align" when a mask has been drawn on the current results. Added tests for both.

- Parts Mixer・Mask Composer: **位置合わせの処理中に窓を閉じると、アプリの終わりに落ちていた**のを直した（「キャンセル」を押して、その 1 枚が終わる前に閉じた時など。Windows では終了コード 0xC0000409。画面では、ふつうに閉じたように見えていました）。今は、いま処理している 1 枚が終わるのを待ってから閉じます。
- 最後の 1 枚の処理中に押した「キャンセル」が無視され、結果が出ていたのを直した。
- この 2 つを見張るテスト（`tests/test_close_while_aligning.py`）を足した。

Fixed in Parts Mixer and Mask Composer: closing the window while "slice & align" was running (for example, right after pressing "Cancel") crashed the app as it exited (exit code 0xC0000409 on Windows; the window seemed to close normally). The window now waits for the piece being aligned to finish. Pressing "Cancel" while the last piece was being aligned was ignored; it now cancels. Added tests for both.

- **Mask Composer で、ブラシで描くと線が遅れていた**のを直した。マウスが動くたびに、全部の差分のプレビューを作り直していました（同梱のサンプルの大きさで 1 回 約 0.2 秒、大きな画像の 3x3 では 約 2 秒）。Parts Mixer と同じく、手を止めてから 0.2 秒後に 1 回だけ作り直します。フェザーのスライダーも同じです。「戻す」「やり直し」「マスクをクリア」で 2 回ずつ作り直していたのも 1 回にした。保存する時は、待っている作り直しを先に済ませるので、描いた直後に保存しても、最新のマスクの絵になります。
- これを見張るテスト（`tests/test_mask_composer.py`）を足した。

Fixed in Mask Composer: drawing with the brush lagged, because every mouse move rebuilt the previews of all the differences (about 0.2 s each time at the size of the bundled sample, about 2 s for a large 3x3 sheet). Like Parts Mixer, the previews are now rebuilt once, 0.2 s after you stop; the feather slider works the same way. Undo, redo and "clear mask" rebuilt them twice; now once. Saving first finishes any pending rebuild, so saving right after drawing saves the latest mask. Added tests.

- **SimpleAligner・Mask Composer の一括保存が、既にあるファイルを確かめずに上書きしていた**のを直した。Parts Mixer と同じく、既にあるファイルの名前を出して「上書きしますか？」と聞きます。SimpleAligner は、保存の名前が「ベース画像の名前_00.png」「_01.png」…で、保存先の初期値がベース画像のフォルダなので、同じ形の名前の入力画像があると、**元の画像を別の画像で上書きすることがありました**。いま読み込んでいる元の画像が含まれる時は、そのことも書きます。
- Mask Composer・SimpleAligner の**個別保存のトリミングを、一括保存と同じ範囲にした**。これまでは、保存する 1〜2 枚だけで範囲を決めていたので、一括保存した画像と大きさ・位置がずれていました（README の「全出力で同一矩形」のとおりになります）。**個別保存した画像の大きさが、前と変わることがあります。**
- Parts Mixer の一括保存で保存できないファイルがあった時は、1 枚ごとにエラーの窓を出したあと、0 枚でも「完了」と出していました。保存できなかったファイルを 1 つの窓にまとめて知らせ、「完了」は出さないようにした。
- これらを見張るテスト（`tests/test_saving.py`）を足した。

Fixed: "save all" in SimpleAligner and Mask Composer overwrote existing files without asking. Like Parts Mixer, they now list the existing files and ask first. SimpleAligner names its files "<base name>_00.png", "_01.png", ... and starts in the base image's folder, so it could overwrite an input image with a different image; the question now says when an existing file is one of the images currently loaded. Saving a single image in Mask Composer and SimpleAligner now trims to the same rectangle as "save all" (as the README says), so its size may differ from before. In Parts Mixer, when some files could not be saved, the failures are now reported together in one message, without "done". Added tests.

- **16bit の PNG**（ペイントソフトが書き出す物など）を読めるようにした。これまでは 8bit に直さずに通していたので、色が崩れ、アルファの無い物はほぼ透明になり、位置合わせは何も言わずに全部失敗していました。読み込む時に 8bit に直します（4 つのツールすべて）。
- 0 バイト・壊れた画像ファイルで、OpenCV のエラーが出ていたのを、「読み込めなかった」として扱うようにした。
- SimpleAligner: グレーの画像をカラーに直して読み込むようにした（グレーのベースに、アルファ付きのカラーの差分を重ねると、プレビューと位置合わせが止まっていました）。ファイルの選択で WebP も選べるようにした。読み込めなかった画像を知らせるようにした（これまでは何も言わず、ベースの読み直しに失敗すると、画面に古いベースが残ったまま中身だけ「ベースなし」になっていました。今は前のベースのままです）。
- これらを見張るテスト（`tests/test_image_loading.py`）を足した。

16-bit PNG files (as written by painting software) are now converted to 8 bits when loaded, in all four tools; before, their colours broke, those without alpha became almost transparent, and alignment silently failed. Empty or broken image files are now treated as unreadable instead of raising an OpenCV error. SimpleAligner now converts grayscale images to colour (a grayscale base with a colour difference that has alpha stopped the preview and the alignment), offers WebP in its file dialogs, and reports images it cannot read; a base image that cannot be read keeps the previous base. Added tests.

- **SimpleAligner でベース画像を替えた時、前のベースで位置合わせした結果が残っていた**のを直した。そのまま一括保存すると、新しいベースと、前のベースに合わせた差分が混ざって出ていました。今は結果を消して「未実行」に戻します（入れた差分画像は残ります。今のベースと中身が同じ画像を開き直しただけなら、結果はそのまま残します）。位置合わせ領域は、大きさが変わった時だけ消します（前は残っていて、新しいベースが小さいと、領域が画像の外になって位置合わせが全部失敗しました）。
- SimpleAligner: 「低スコアのみ再試行」の後、選んでいる画像のプレビューを描き直すようにした。ベースを読んで画面に合わせた時、倍率の表示を合わせた。位置合わせ領域を画像の端の外まで引いた時の大きさと位置を直した（「小さすぎる」の確認を、画像の範囲で切ってから行う）。「要調整」の数を、「低スコアのみ再試行」の対象と同じ基準で数えるようにした。
- これらを見張るテスト（`tests/test_simple_aligner_state.py`）を足した。

Fixed in SimpleAligner: after changing the base image, the results aligned to the previous base were kept, and "save all" mixed them with the new base. They are now cleared (the difference images stay in the list; reopening an image identical to the current base keeps them); the alignment region is cleared only when the size changes (before, it stayed and could fall outside a smaller base, so every alignment failed). The preview is redrawn after "retry low scores only", the zoom label shows the fitted scale after loading a base, a region dragged past the edges of the image is clipped before its size is checked, and the "needs adjustment" count uses the same rule as "retry low scores only". Added tests.

- Mask Composer: **分割サイズを変えたあとの「分割＆位置合わせ」で、描いたマスクが何も言わずに消えていた**のを直した（2x2 → 3x3 → 2x2 と戻した時など）。やり直しの確認を、処理の結果があるかではなく、キャンバスにマスクが描いてあるかで決めます（Parts Mixer も同じ形にした）。
- Parts Mixer: 新しい画像を読んだ時に、目・口のキャンバス・4 パターンのプレビュー・「処理済み（再実行）」の表示を、処理前の状態に戻すようにした（Mask Composer と同じ）。前は、前の画像とマスクが残っていました。
- これらを見張るテスト（`tests/test_mask_composer.py`・`tests/test_parts_mixer.py`）を足した。

Fixed in Mask Composer: after changing the grid size (for example 2x2 → 3x3 → 2x2), "slice & align" silently cleared the drawn mask. The re-run question now depends on whether a mask is drawn on the canvas, not on whether results exist (Parts Mixer works the same way). Parts Mixer now resets the eye and mouth canvases, the four previews and the "done (re-run)" button when a new image is loaded, like Mask Composer; before, the previous image and its masks stayed. Added tests.

- 中の整理（使い方は変わりません）: どこからも使われていないコード（PySide6 では必ず落ちる `convert_from_qimage` など）を消した。高さ 1px の画像で合成が落ちる所を直した。Qt の古い書き方（`QMouseEvent.pos()`）を今の書き方にした。CI で Python 3.10 と 3.14 を試すようにし、uv の版を固定した。テストの後始末を丈夫にした。

Internal clean-up (no change in use): removed unused code (including `convert_from_qimage`, which always failed with PySide6), fixed compositing of images one pixel tall, replaced the deprecated `QMouseEvent.pos()`, run CI on Python 3.10 and 3.14 with a pinned uv, and made the test clean-up more robust.

- 表示の細かいずれを直した: GridTiler の「出力サイズ」の表示が、実際に保存される大きさと 1px ずれることがあった（例: 1700x1000 の 2x2 で、表示 2400x1411・保存 2400x1410）。Parts Mixer で「フィット」のあとに縮小を押すと、合わせた倍率より大きくなっていた（倍率の表示も、Mask Composer と同じく % にした）。確認の窓のボタンなど、Qt の標準の文字を日本語にした（「Yes」「No」→「はい」「いいえ」。4 つのツールすべて）。
- これらを見張るテスト（`tests/test_display_details.py`）を足した。

Fixed small display issues: GridTiler's "output size" could differ by one pixel from the size actually saved (for example 2400x1411 shown, 2400x1410 saved for a 1700x1000 image in 2x2); in Parts Mixer, zooming out right after "fit" made the previews larger than the fitted size (the zoom label now shows a percentage, as in Mask Composer); and Qt's standard texts such as the Yes/No buttons are now in Japanese in all four tools. Added tests.

- **保存の途中で失敗すると、上書きしようとしたファイルが壊れていた**のを直した。保存先へじかに書いていたので、上書きを認めたあとで（容量不足などで）失敗すると、前のファイルが途中で切れた物になっていました（読み込んでいる元の画像を上書きする時は、元の画像を失いました）。今は同じフォルダの一時ファイルに書き終えてから置き換えるので、失敗しても前のファイルが残ります（4 つのツールすべて）。ファイルを閉じる時の失敗も、保存の失敗として知らせます。置き換える先をウイルス対策などが一瞬開いている時は、少し待って何回か試します。
- Parts Mixer: 保存する前に、待っているプレビューの作り直しを済ませるようにした（Mask Composer と同じ）。描いた直後に保存しても最新のマスクの絵になることを、フォルダを選ぶ窓が開いている間に作り直しが済むことに頼らずに守ります。
- これらを見張るテスト（`tests/test_saving.py`）を足した。

Fixed: when a save failed partway (for example, on a full disk) after you agreed to overwrite a file, the old file was left truncated, because images were written directly over it. Images are now written to a temporary file in the same folder and then swapped in, so a failed save keeps the old file (all four tools). Errors when the file is closed are reported as failures too, and a swap blocked for a moment (for example, by antivirus software) is retried. Parts Mixer now finishes any pending preview rebuild before saving, like Mask Composer, instead of relying on it happening while the folder dialog is open. Added tests.

- **透明な画像の輪郭や縁が黒ずむことがあった**のを直した。位置合わせで小数 px 動かす・回転する時と、GridTiler の縮小、分割の端数のピースの大きさ合わせで、アルファを掛けずに補間していたので、透明な所の色（ふつうは黒）が混ざっていました。くっきりした輪郭（アンチエイリアスの無い物）では縁の画素の色が半分近くまで暗くなり、なめらかな輪郭では数段ほどでした。色にアルファを掛けてから補間します。ずれていないピース（整数 px の移動）は、前と同じく元の画素をそのまま写します。
- **自動トリミングのあとに、空白や暗い縁が残ることがあった**のを直した。有効領域の共通部分の外接矩形で切っていたので、回転を含む位置合わせでは四隅に空白の三角形が残り、小数 px の移動では、外側の空白と混ざった縁の 1 列（半透明で暗い）が残っていました。今は、共通部分に収まるいちばん広い矩形で切り、混ざった縁は有効領域に入れません。**回転や小数 px の移動があった時は、保存される画像が前より小さくなります**（小数の移動では 1px。回転では、1024x1024 の時に 0.5° で 1 辺 10px、2° で 34px ほど）。整数 px の移動だけなら、前と同じ大きさです。
- これらを見張るテスト（`tests/test_alpha_and_trim.py`）を足した。

Fixed: outlines and image edges could darken when alignment moved a piece by a fraction of a pixel or rotated it, when GridTiler shrank an image, and when an odd-sized piece was resized, because colours were interpolated without their alpha and mixed with the colour of transparent pixels (usually black). Hard (non-antialiased) outlines lost up to about half the brightness of their edge pixels; smooth outlines changed by only a few levels. Colours are now premultiplied by alpha before interpolation; pieces that did not move (whole-pixel shifts) are still copied exactly as before. Auto-trim cropped to the bounding box of the common valid region, so it left blank triangles in the corners after an alignment with rotation, and a darkened, semi-transparent one-pixel edge after a fractional shift. It now crops to the largest rectangle inside the common region and leaves edges mixed with the blank outside out of the valid region. **After rotation or fractional shifts, saved images are smaller than before** (1 px for fractional shifts; for rotation, about 10 px per side at 0.5° and 34 px at 2° for a 1024x1024 image). With whole-pixel shifts only, the size is unchanged. Added tests.

- **プレビューで、透明な所が、そこに残っている色（ふつうは黒）で見えていた**のを直した（Mask Composer・Parts Mixer のプレビューと SimpleAligner）。アルファを捨てて表示していたので、半透明の輪郭も不透明に見えていました。今はチェッカーボードの上に重ねて見せます（保存する画像は変わりません）。
- **幅か高さが数 px の細い画像で、プレビューやサムネイルが止まっていた**のを直した。縮めた大きさが 0 になって例外が出ていました（Parts Mixer・Mask Composer では、画像の読み込みも途中で止まっていました）。
- Mask Composer のプレビューと SimpleAligner でも、「ウィンドウに合わせる」で小さくしたあとに縮小を押すと大きくなっていたのを直した（縮小の下限を、合わせる時の下限と同じにした）。
- Mask Composer: 分割サイズを変えて結果を捨てたあとも「一括保存」が押せたままで、押すと「保存できる画像がありません」と出ていたのを直した。
- 合成で、マスクのぼかしの所の色が 1 段暗くなることがあったのを直した（切り捨てを四捨五入にした）。
- これらを見張るテスト（`tests/test_display_details.py`・`tests/test_mask_composer.py`・`tests/test_alpha_and_trim.py`）を足した。

Fixed: the previews in Mask Composer, Parts Mixer and SimpleAligner dropped the alpha channel, so transparent areas showed whatever colour they held (usually black) and semi-transparent outlines looked opaque; they are now shown over a checkerboard (saved images are unchanged). Very thin images (a few pixels wide or tall) stopped the preview and thumbnails, and in Parts Mixer and Mask Composer also stopped loading, because the shrunk size became zero. In Mask Composer and SimpleAligner, zooming out after "fit" made the preview larger; the zoom-out limit now matches the fit limit. In Mask Composer, "save all" stayed enabled after changing the grid size discarded the results. Compositing truncated instead of rounding, so feathered mask edges could come out one level darker. Added tests.

- Mask Composer: 画像を読み込んだあとに分割サイズを変えた時も、画像がその分割サイズで割り切れるかを確かめるようにした（読み込みの時と、Parts Mixer と同じ）。前は確かめずに「分割＆位置合わせ」ができ、端数を含む端のコマを縮めて、ほかのコマと大きさをそろえていました。割り切れない時は、そのことを知らせて、「分割＆位置合わせ」を押せなくします。「処理」の枠の見出し（「2x2 分割 → 位置合わせ」）も、分割サイズに合わせて変えるようにした（前は 3x3 にしても 2x2 のままでした）。
- Mask Composer: マスクのキャンバスの「ウィンドウに合わせる」を、実際の表示欄の大きさに合わせるようにした（前は、表示欄の大きさに関係なく 600x500 に合わせていました）。大きな画像で、合わせる倍率がキャンバスの下限（10%）を切る時に、倍率の表示が実際（10%）と違う値（例えば 4%）になっていたのも直した。
- これらを見張るテスト（`tests/test_mask_composer.py`）を足した。

In Mask Composer, changing the grid size after loading an image now checks that the image divides evenly by the new size, as loading does and as Parts Mixer does. Before, "slice & align" ran anyway and shrank the edge pieces, which hold the remainder, to the size of the others; now it says so and disables "slice & align". The heading of the "process" box ("2x2 slice → align") now follows the grid size; it stayed "2x2" after switching to 3x3. The mask canvas's "fit to window" now fits the actual canvas area instead of a fixed 600x500, and with a large image its zoom label no longer shows a value below the canvas's 10% minimum (for example 4%) while the canvas is at 10%. Added tests.

- **SimpleAligner で、位置合わせの間、窓が固まっていた**のを直した。「選択画像を位置合わせ」「全画像を一括位置合わせ」「低スコアのみ再試行」を、窓とは別のスレッドで 1 枚ずつ行います（Mask Composer・Parts Mixer と同じ）。前は、終わるまで窓が描き直されず、進捗の窓も 4 秒たつまで出ないので、その間は「キャンセル」も押せませんでした（1209x2166 の差分 6 枚で 1.2 秒、窓が止まったまま）。今は、位置合わせの間も窓が動き、一覧と「実行済み」の数が 1 枚ごとに進み、選んでいる画像は結果が出るとすぐ見えます。
- 「キャンセル」は、いま位置合わせしている 1 枚が終わったところで止め、「中止」と、処理した枚数を知らせます（前は、途中で止めても「完了」と出ていました）。1 枚の位置合わせで例外が起きても、その画像を「要調整」にして残りを続けます（前は一括の処理ごと止まりました）。処理の間は、ベース・差分画像・位置合わせ領域の変更と保存を受け付けません。処理中に窓を閉じると、いまの 1 枚が終わるのを待ってから閉じます。
- SimpleAligner: 差分をプレビューに重ねる計算を速くした（1209x2166 で 1 回 0.21 秒 → 0.02 秒。位置合わせが終わった時と、一覧で画像を選ぶたびに描き直します）。色は正確な値の四捨五入になり、前の切り捨てより 1 段明るくなることがあります。
- これらを見張るテスト（`tests/test_simple_aligner_worker.py`・`tests/test_close_while_aligning.py`・`tests/test_display_details.py`）を足した。

Fixed in SimpleAligner: the window froze while aligning. "Align selected image", "align all" and "retry low scores only" now align one image at a time in a separate thread, as Mask Composer and Parts Mixer do. Before, the window did not redraw until alignment finished, and the progress dialog only appeared after 4 seconds, so "Cancel" could not be pressed before then (six 1209x2166 images took 1.2 s with the window frozen). Now the window keeps working, the list and the "done" count advance image by image, and the selected image shows its result as soon as it is ready. "Cancel" stops once the image being aligned is finished and reports "stopped" with the number processed; it used to say "done". An exception while aligning one image marks that image as needing adjustment and the rest continue; it used to stop the whole batch. While aligning, changing the base, the images or the alignment region, and saving, are refused, and closing the window waits for the image being aligned. The overlay in SimpleAligner's preview is now blended with OpenCV (0.21 s → 0.02 s per redraw at 1209x2166; it is redrawn when alignment finishes and each time you select an image); colours are rounded instead of truncated, so they can be one level brighter than before. Added tests.

- **窓が低いと、操作の列のボタンや数値欄が押しつぶされ、文字が読めなかった**のを直した。Mask Composer は、1080p の画面では最小の大きさ（1400x900）で開き、「分割＆位置合わせ」などの文字が見えませんでした。SimpleAligner・GridTiler も、窓を小さくすると同じでした。今は、操作の列（Mask Composer・Parts Mixer は左、SimpleAligner は右、GridTiler は全体）が窓に収まらない時は、どれも元の高さのまま、列を縦にスクロールできます。窓を開く時の大きさは変わりません。
- 列をスクロールできる時は、数値欄・選択欄・スライダーの上でホイールを回しても、値は変えずに列を動かします（気づかずに分割サイズやしきい値を変えないように）。値をホイールで変えたい時は、その欄をクリックするか、Tab で選んでください。列が全部見えている時は、前と同じです。
- これらを見張るテスト（`tests/test_control_columns.py`）を足した。

Fixed: when a window was too short for its column of controls, the buttons and fields in it were squeezed until their text could not be read. On a 1080p screen Mask Composer opens at its minimum size (1400x900), where "slice & align" and other buttons were unreadable; SimpleAligner and GridTiler did the same when made small. The control columns (on the left in Mask Composer and Parts Mixer, on the right in SimpleAligner, the whole window in GridTiler) now keep their full height and scroll vertically when they do not fit. Windows still open at the same size. While a column can scroll, turning the wheel over a number field, drop-down list or slider scrolls the column instead of changing the value, so that the grid size or a threshold is not changed by accident; click the field or Tab to it to change it with the wheel. When the whole column fits, the wheel works as before. Added tests.

- **Mask Composer で「ウィンドウに合わせる」を押すと、隠れている差分のタブだけ小さく合わせていた**のを直した。プレビューごとに合わせていたので、まだ欄の大きさが決まっていない隠れたタブは、見えているタブより小さくなっていました（同梱のサンプルで ベース 91%・差分 64%。倍率の表示は 91%）。その差分のタブで縮小を押すと、逆に大きくなりました。今は、見えているタブで合わせた倍率を、全部のタブに使います。
- **Mask Composer・Parts Mixer で、プレビューの上でホイールを回すと、そのプレビューだけ 500% まで拡大できた**のを、ボタンと同じ 300% で止めるようにした。倍率の上限・下限は、名前の付いた値（`PreviewWidget.MIN_SCALE` など）にまとめた。
- **Mask Composer で、画像を読み込んだ後だけ、処理のボタンが「[ ] 分割＆位置合わせ」になっていた**のを直した。窓を開いた時・分割サイズを変えた時・Parts Mixer と同じ「分割＆位置合わせ」にした。画像の読み込みと分割サイズの変更で、前の結果を捨てる処理を 1 つにまとめました（Parts Mixer も）。描いたマスクは前と同じく、分割サイズを変えた時は残り、新しい画像を読んだ時に消えます。
- 位置合わせのスレッドを `align_workers.py` にまとめた（Mask Composer・Parts Mixer の「分割＆位置合わせ」と、SimpleAligner の位置合わせ）。Parts Mixer は、Mask Composer のファイルから借りるのをやめました。1 枚の合わせ方も 1 つ（SimpleAligner と同じ計算）にしました。位置合わせの結果は前と同じです（同梱のサンプルの 2x2・3x3 などで、画素まで同じことを確かめました）。
- これらを見張るテスト（`tests/test_align_workers.py`・`tests/test_reset_and_zoom_limits.py`）を足した。

Fixed in Mask Composer: "fit to window" for the previews fitted the hidden difference tabs smaller than the visible tab, because each preview was fitted on its own and hidden tabs have not been laid out yet (with the bundled sample: base 91%, differences 64%, while the zoom label said 91%); zooming out on such a tab then made it larger. The scale fitted on the visible tab is now used for every tab. In Mask Composer and Parts Mixer, the mouse wheel over a preview could zoom that preview alone up to 500%; it now stops at 300%, like the zoom buttons, and the zoom limits are named constants (`PreviewWidget.MIN_SCALE` and so on). In Mask Composer, the process button read "[ ] slice & align" only after loading an image; it now reads "slice & align", as when the window opens, after changing the grid size, and in Parts Mixer. Loading an image and changing the grid size now discard the previous results through one shared method (in Parts Mixer too); as before, changing the grid size keeps the drawn mask and loading a new image clears it. The alignment threads now live in `align_workers.py` (Mask Composer's and Parts Mixer's slice & align, and SimpleAligner's alignment): Parts Mixer no longer imports them from Mask Composer's file, and every tool aligns an image with the same function as SimpleAligner. Alignment results are unchanged, pixel for pixel, on the bundled sample at 2x2 and 3x3, among other cases. Added tests.

## [1.1.0] - 2026-11-28

### 直した不具合（Parts Mixer）

- **「目ON 口OFF」と「目OFF 口ON」の絵が、入れ替わっていた**のを直した。プレビューの枠と、保存されるファイル（`_eyeON_mouthOFF.png`・`_eyeOFF_mouthON.png`）の両方です。最初の公開版からの不具合でした。**直す前に保存したファイルは、この 2 枚の中身が、名前と逆になっています。**
- 位置合わせのあとの、目ソース・口ソースの初期値を、README のプロンプトで作る表情シートに合わせた（目ソース = 左下、口ソース = 右上）。前は逆でした。
- この 2 つを見張るテスト（`tests/test_parts_mixer.py`）を足した。

Fixed in Parts Mixer: the "eyes ON / mouth OFF" and "eyes OFF / mouth ON" images were swapped, both in the preview and in the saved files (`_eyeON_mouthOFF.png`, `_eyeOFF_mouthON.png`); files saved before this fix have those two swapped. The default eye and mouth sources now match the expression sheet made with the prompt in the README (eyes: bottom left, mouth: top right). Added tests for both.

### 位置合わせの整理

- 位置合わせの説明を、実際の動きに合わせた。これまで「AKAZE がメイン、ORB は予備」と書いていましたが、AKAZE は、最初の公開版から、内部のエラー（OpenCV に無い定数の指定）で毎回失敗し、ORB に切り替わっていました。**実際に動いていたのは、ずっと ORB です。** 動いていなかった AKAZE のコードを外し、README を直しました。位置合わせの結果は、直す前と同じです。
- OpenCV を 4.13 → 5.1 に更新。OpenCV 5 の `opencv-python` には AKAZE が入っていません。

Alignment has in practice always used ORB: the AKAZE path failed on every call since the first release (it referred to a constant that does not exist in OpenCV) and fell back to ORB. Removed the dead AKAZE code and corrected the README; alignment results are unchanged. Updated OpenCV from 4.13 to 5.1 (its `opencv-python` package no longer includes AKAZE).

### そのほか

- 依存パッケージを更新（PySide6 6.10.1 → 6.12.0、NumPy 2.4.1 → 2.5.5、OpenCV 4.13 → 5.1）。既知の脆弱性は、更新の前もあとも ありません。
- 動作の確かめ（`tests/test_smoke.py`）を足した。位置合わせ・画像の読み書き・4 つのツールの窓を、画面を出さずに確かめます。
- GitHub Actions での自動検査（Windows・Linux。依存パッケージの既知の脆弱性の検査を含む）と、Dependabot の設定を足した。
- セキュリティポリシー、サポート、開発への参加の案内、Issue と Pull Request のテンプレートを足した。

Updated dependencies (PySide6 6.12.0, NumPy 2.5.5, OpenCV 5.1), added smoke tests, CI on Windows and Linux with a vulnerability check, Dependabot, and the security, support and contributing guides with issue and pull request templates.

## 2026-02-08（1.0.0 のあとの更新）

- 位置合わせで生じた端の空白を、保存のときに自動でトリミングする機能を追加（`mask_composer.py`・`parts_mixer.py`・`simple_aligner_app.py`）。
- 位置合わせのスコアと成功率の表示、スコアの低い画像をやり直す導線、ツールの設定の自動保存を追加。

Added auto-trimming of alignment borders when saving, alignment status with scores, a re-tuning flow for low-score images, and saved tool settings.

## 1.0.0 - 2026-01-31

- 最初の公開版。 / First public release.

[1.1.0]: https://github.com/rotejin/EasyPNGTuber/releases/tag/v1.1.0
