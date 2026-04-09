# ollama-gemma4 project -Ollamaを使った gemma4の推論repository-

## 1. パラメータのダウンロード
gemma4:26bのパラメータをDLし、どこかに保存する。今回は `/media/ohmasa/hdd2/ohmasa/models/_data` を想定

## 2. dockerのbuild
```bash
docker build -t my-ollama:latest .
```

## 3. dockerのstart
```bash
docker start ollama-gemma
```

## 4. dockerのrunし、webUIをインストールする（初回のみ）
```bash
bash DockerRun.sh
```

## 5. web UIを利用する
ブラウザで `http://localhost:3000` へアクセスし、利用する

## 6. コンテナ内のモデルの確認（モデル未取得の場合は取得）
```bash
docker exec -it ollama-gemma bash
ollama list
```
モデル未習得の場合は以下で取得
```bash
ollama pull gemma4:26b
```

## 7. CLIでの対話実行
上記6でdocker内に入った上で
```bash
ollama run gemma4:26b
```
