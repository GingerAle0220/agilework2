# MOE-3 容量実験

入口は `train_python/MOE3CapacityExperiment.ipynb` です。train_pythonを作業フォルダとして開き、設定を確認して `RUN=True` にします。既存ヘッダや測定データは変更しません。学習元はNN4と同じ遮光・50 msで取得した校正のみの3.3-1、6.4-1です。

## 自動処理

- 40、60、80、100…と20刻み。40次元は既存NN4ヘッダを自動読込みして再利用。60次元以降はseed=42、Adam、学習率0.01、50,000エポック、L1係数1e-6で学習。
- モデル、ヘッダ、3ボタンのセンサースケッチ、ビルド結果を各次元のフォルダへ保存。
- PythonからArduino IDE同梱のCLIでUNO R4 WiFi用にコンパイル。IDEの画面操作は不要。
- 最初のコンパイル失敗で停止。ログにメモリ超過が出ているか必ず確認。構文・環境エラーをハードウェア限界と扱わない。
- 400次元で失敗しなければ安全上限到達として終了。MAX_DIMを増やして続ける場合はSTARTも変更し、別runとして扱う。20刻みの最後の成功と最初の失敗による区間であり、厳密な最大次元ではない。
- 自動で書込みはしない。スケッチをIDEで開き、手動で書き込む。

`STORAGE="ram"` は従来の変更可能float配列。`"const"` は定数配置の比較。両者の限界は別々に測定する。同じパラメータ・seedを使い、配置方式の違いを記録する。constが実際にFlashに置かれているかはビルドのELF/mapでも確認する。生成スケッチは実際のセンサー・校正・記録・NN推論を含むため、推論が丸ごと最適化で消えるだけの空スケッチではない。

## 結果

`result/MOE3Capacity/日時/summary.csv`

- model_bytes: float32の全重み・バイアスの理論バイト数
- header_text_bytes: .hのテキスト容量（メモリ使用量とは別）
- flash_bytes / static_ram_bytes: コンパイル時の使用量。空欄は未取得
- layer_arrays_bytes: 隠れ層2層のfloat配列の理論容量
- image_bytes_8x8: uint8_tの8×8×3=192 B（malloc管理領域等を除く）
- train_mse_*: 学習33色のMSEであり、未知色に対する評価ではない

manifest.jsonに入力ファイルのハッシュ、設定、Python/Torch/NumPy/Arduino CLI・ボード情報、元スケッチのハッシュを保存。元スケッチの変更により結果が変わるため、この記録を維持する。

## 実行時ログ

実機へ生成スケッチを書き込んでから、Arduino IDEのシリアルモニタを閉じる。train_pythonのターミナルで次を実行（ポートと保存先は変更）：

```sh
python MOE3Experiment/record_serial.py --port /dev/cu.usbmodemXXXX --dimension 40 --storage ram --output result/MOE3Runtime/d40_ram_01
```

端末で `8.8` と入力し、黒白校正、記録、画像出力、取消・再記録を実施。Ctrl+Cで終了。通常の全ログをserial.log、MOE3行をmemory.csvへ保存。シリアル接続時に自動リセットされない場合は、接続後にRESETして開始する。保存先は既存フォルダを上書きしない。

`min_observed_stack_heap_gap` はMSPとsbrk(0)の間隔の最小観測値である。これは空きRAM総量でも厳密なピーク使用量でもなく、割込み中や未観測のピーク、ヒープ内空き領域、別スタック等を網羅しない。コンパイル成功だけで正常動作を保証しない。正常動作の記録と併せて評価し、安全余裕が必要ならスタック使用量の追加解析を行う。

依存: numpy, pillow, torch。NotebookはJupyter。実機ログにはpyserial。既存仮想環境を利用できる。自動インストール・ボード更新は行わない。

40次元のramヘッダは元ファイルとバイト単位で一致します。const実験では数値表記を維持して宣言のみconst floatへ変更します。元ヘッダは変更しません。別の40次元ヘッダを使う場合は--baseline-headerで指定できます。

現在はtrain_python/model_parameters.hも自動登録し、次元に対応する既存ヘッダを再利用します（今回60次元）。40次元だけの固定処理ではありません。追加は--reuse-headerで指定できます。同一次元で異なる複数ヘッダが登録された場合は停止します。
