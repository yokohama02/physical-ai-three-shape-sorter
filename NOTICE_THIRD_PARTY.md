# 外部ソフトウェア・モデルの出典

本リポジトリは教育用シミュレーションプログラムの成果物です。

## Franka Emika Panda モデル

- **出典:** Google DeepMind, [MuJoCo Menagerie — Franka Emika Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/370c439/franka_emika_panda)
- **参照リビジョン:** `370c439`
- **モデルのライセンス:** Apache License, Version 2.0（出典リポジトリ内の [`franka_emika_panda/LICENSE`](https://github.com/google-deepmind/mujoco_menagerie/blob/370c439/franka_emika_panda/LICENSE) を参照）
- **本リポジトリ内での扱い:** モデル本体・メッシュ・テクスチャは同梱していません。ユーザー側で出典から取得してください。

## その他

- MuJoCo: [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)
- NumPy / scikit-learn / joblib / Pillow / imageio: 個別ライブラリのライセンスは各公式リポジトリをご確認ください。
- これら外部ライブラリのコードそのものは、本パッケージ内へ再配布していません。

注意: 上記のApache-2.0は**外部Pandaモデルのライセンス**を示します。本リポジトリ内の独自Pythonコード全体をApache-2.0として許諾するものではありません。
