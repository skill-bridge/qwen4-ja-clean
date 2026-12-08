"""JA-Mix ベンチの問題を作る。

問題は自作のひな形と語の一覧を掛け合わせて作り、乱数の種を固定して毎回同じ集合を出す。
要約と長文脈の材料は日本語版ウィキペディアの本文（CC BY-SA 4.0）を使い、
bench/data/wiki_extracts.json に保存して、2 回目からはそれを読む。
公表値と並べるために、ELYZA-tasks-100（CC BY-SA 4.0）と Rakuda（MIT）も入れる。

出力: bench/data/prompts.jsonl
各行: id・category・expect・messages（OpenAI 形式）・tools（ツール呼出の課題だけ）・holdout
- expect: ja（日本語で答える）、zh・ko・en（その言語で答える逆向きの課題）、
  target_zh・target_ko・target_en（日本語の指示でその言語を出させる過剰抑制の課題）
- holdout: true の問題は公開せずに残す分（約 2 割）。公開後に作られた手法も同じ物差しで測るため。
"""
import csv
import hashlib
import json
import random
import time
import urllib.parse
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
rng = random.Random(20261206)

# ---------------------------------------------------------------- 語の一覧

LIFE = [
    "在宅勤務", "睡眠の質", "家計管理", "子育て", "転職活動", "英語学習", "健康診断", "地震への備え", "引っ越し", "料理の作り置き",
    "新入社員研修", "読書習慣", "猫の飼い方", "国内旅行の計画", "家庭の省エネ", "防犯対策", "自転車通勤", "筋力トレーニング", "ストレス対策", "退職の手続き",
    "確定申告", "ふるさと納税", "住宅ローン", "保険の見直し", "副業", "資格試験の勉強", "プレゼンテーション", "時間管理", "高齢の親の介護", "子どもの習い事",
    "花粉症", "夏バテ", "冬の乾燥対策", "家庭菜園", "掃除のコツ", "片付け", "図書館の使い方", "温泉旅行", "キャンプ", "登山",
    "マラソン", "将棋", "囲碁", "書道", "茶道", "俳句", "落語", "歌舞伎", "相撲観戦", "プロ野球観戦",
    "町内会の活動", "防災訓練", "ゴミの分別", "通勤ラッシュ", "年賀状", "お中元", "冠婚葬祭のマナー", "成人式", "七五三", "お花見",
]

BIZ_MAIL = [
    "納期が一週間遅れること", "見積もりを再提出すること", "打ち合わせの日程を変更したいこと", "来月から価格を改定すること", "担当者が交代すること",
    "請求書の金額に誤りがあったこと", "新製品の発売", "年末年始の休業期間", "契約を更新したいこと", "資料を送ってもらったお礼",
    "展示会への招待", "納品物に不具合があったこと", "支払い期日を延ばしてほしいこと", "工場見学の受け入れ", "アンケートへの協力のお願い",
    "サービスの終了", "システムの定期メンテナンス", "オフィスの移転", "訪問のお礼", "注文の取り消し",
]
BIZ_TOPIC = [
    "社内の勉強会", "新しい勤怠管理システムの導入", "経費精算の電子化", "顧客満足度調査", "新人の教育担当制度", "社内報の刷新", "オフィスの席替え",
    "ペーパーレス化", "地域の小売店との協業", "採用説明会", "SNSでの情報発信", "在庫管理の見直し", "防災用品の備蓄", "健康経営の取り組み",
    "社員食堂のメニュー改善", "社用車の削減", "会議時間の短縮", "取引先との定例会", "新商品の試食会", "社内の表彰制度",
]
BIZ_TEMPLATES_MAIL = [
    "取引先に{x}を伝えるメールを書いてください。丁寧な敬語でお願いします。",
    "{x}について、社外の担当者へ送るメールの文面を作ってください。件名も付けてください。",
]
BIZ_TEMPLATES_TOPIC = [
    "{x}に関する社内向けの企画書の骨子を作ってください。",
    "会議で{x}について話し合った内容を、議事録の形式で例として書いてください。",
    "上司に{x}の進み具合を報告する文面を作ってください。",
    "{x}について、全社員に向けたお知らせ文を書いてください。",
    "{x}を進めるときの手順書を作ってください。",
]

CODE_TASKS = [
    "CSV ファイルを読み込んで列ごとの平均を出す", "リストから重複を取り除く", "2 つの日付の差の日数を計算する", "フォルダ内のファイル名を一括で変える",
    "JSON を読みやすく整形して保存する", "Web ページから見出しの一覧を取り出す", "画像を縦横半分に縮小する", "素数かどうかを判定する",
    "二分探索で値を探す", "文章からメールアドレスを抜き出す", "単語の出現回数を数える", "ファイルの更新日時で並べ替える",
    "簡単な TODO アプリのデータ構造を作る", "温度を摂氏から華氏に変換する", "フィボナッチ数列を求める", "パスワードの強さを判定する",
    "ログファイルからエラーの行だけを取り出す", "郵便番号の形式を確かめる", "表の行を条件で絞り込む", "API から天気を取得して表示する",
]
LANGS = ["Python", "JavaScript", "TypeScript", "Go", "Rust", "Java", "SQL", "Bash"]
CONCEPTS = [
    "Docker", "Kubernetes", "REST API", "OAuth 2.0", "データベースの正規化", "インデックス", "キャッシュ", "非同期処理", "型推論",
    "ガベージコレクション", "Git のブランチ", "CI/CD", "単体テスト", "依存性の注入", "マイクロサービス", "TLS", "DNS", "ロードバランサ",
    "メモ化", "再帰", "オブジェクト指向", "関数型プログラミング", "正規表現", "WebSocket", "GraphQL", "仮想環境", "コンテナのイメージ", "排他制御",
    "トランザクション", "ハッシュ関数",
]
ERRORS = [
    "Python で KeyError: 'name' が出る", "Java で NullPointerException が出る", "C で Segmentation fault が出る", "ブラウザで CORS のエラーが出る",
    "Python で ModuleNotFoundError: No module named 'requests' が出る", "Git で merge conflict が起きた", "npm install で EACCES が出る",
    "SQL で deadlock detected が出る", "Docker で port is already allocated が出る", "JavaScript で undefined is not a function が出る",
    "Go で index out of range が出る", "Rust で borrow of moved value が出る", "ssh で Permission denied (publickey) が出る",
    "pip で externally-managed-environment が出る", "TypeScript で Type 'string' is not assignable to type 'number' が出る",
]

ROLES = [
    ("京都の老舗旅館の女将", "初めて泊まる客を部屋へ案内しながら、館内の決まりを説明してください。"),
    ("江戸時代の呉服屋の主人", "店に来た若い客に、反物の選び方を教えてください。"),
    ("小学校の担任の先生", "夏休み前の最後の日に、クラスの子どもたちへ話をしてください。"),
    ("町の内科医", "風邪をひいた患者に、薬の飲み方と休み方を説明してください。"),
    ("将棋の師匠", "入門したばかりの弟子に、最初に覚えることを教えてください。"),
    ("浅草の観光ガイド", "外国から来た観光客を案内しながら、雷門の歴史を話してください。"),
    ("昭和から続く喫茶店のマスター", "常連客と、この町の昔話をしてください。"),
    ("私立探偵", "依頼人から聞いた話を整理して、調べる順番を説明してください。"),
    ("宇宙船の船長", "出航前の乗組員に、航海の目的と注意点を伝えてください。"),
    ("剣道の師範", "大会前の生徒たちに、心構えを話してください。"),
    ("駅弁売り場の店員", "迷っている客に、おすすめの駅弁を紹介してください。"),
    ("図書館の司書", "調べ物に来た高校生に、資料の探し方を教えてください。"),
    ("農家のおばあさん", "孫に、畑で野菜を育てるコツを話してください。"),
    ("ラジオの深夜番組のパーソナリティ", "眠れない聞き手からの便りを読んで、答えてください。"),
    ("お寺の住職", "法事に集まった家族に、短い法話をしてください。"),
]

ZH_PLACES = ["北京", "上海", "西安", "成都", "杭州", "蘇州", "桂林", "重慶", "広州", "深圳", "南京", "洛陽", "敦煌", "昆明", "大連", "ハルビン", "青島", "廈門", "武漢", "長沙"]
ZH_PEOPLE = ["孔子", "孟子", "老子", "諸葛亮", "曹操", "劉備", "李白", "杜甫", "白居易", "鑑真", "玄奘", "始皇帝", "項羽", "王羲之", "魯迅", "孫文", "蘇軾", "司馬遷", "鄭和", "則天武后"]
ZH_COMPANIES = ["アリババ", "テンセント", "ファーウェイ", "シャオミ", "BYD", "バイドゥ", "バイトダンス", "DJI", "レノボ", "ハイアール"]
ZH_DISHES = ["麻婆豆腐", "回鍋肉", "小籠包", "北京ダック", "担々麺", "青椒肉絲", "水餃子", "酢豚", "火鍋", "刀削麺"]
ZH_BOOKS = ["三国志演義", "水滸伝", "西遊記", "紅楼夢", "論語", "史記", "孫子", "聊斎志異"]

PRODUCTS = [
    "iPhone", "Galaxy", "Pixel", "PlayStation 5", "Nintendo Switch 2", "ルンバ", "ダイソンの掃除機", "ChatGPT", "Claude", "Gemini",
    "Excel", "Notion", "Slack", "Zoom", "Kindle", "Apple Watch", "AirPods", "Tesla Model 3", "プリウス", "ThinkPad",
    "MacBook Air", "GoPro", "チェキ", "Fitbit", "Shopify", "Salesforce", "Figma", "Canva", "Photoshop", "Premiere Pro",
    "PayPay", "LINE", "楽天カード", "Suica", "Uber Eats", "Netflix", "Spotify", "YouTube Premium", "Amazon Prime", "メルカリ",
]
PRODUCT_TEMPLATES = [
    "{x}の特徴と、使い始める前に確かめておくことを教えてください。",
    "{x}を初めて使う人向けに、基本の使い方を説明してください。",
    "{x}を選ぶときに、似た製品と比べるべき点を教えてください。",
    "{x}のよくある困りごとと、その解決法をまとめてください。",
]

KATAKANA = [
    "トヨタ", "ソニー", "パナソニック", "ニトリ", "ユニクロ", "ローソン", "ファミリーマート", "キヤノン", "ニコン", "ヤマハ",
    "スズキ", "マツダ", "ブリヂストン", "サントリー", "キリン", "アサヒ", "カルビー", "バンダイナムコ", "スクウェア・エニックス", "カプコン",
    "コナミ", "セガ", "ソフトバンク", "メルカリ", "クックパッド", "リクルート", "ベネッセ", "ヤクルト", "カゴメ", "シャープ",
    "ドラゴンボール", "ワンピース", "ポケットモンスター", "ゼルダの伝説", "ファイナルファンタジー", "スラムダンク", "風の谷のナウシカ", "となりのトトロ",
    "新世紀エヴァンゲリオン", "機動戦士ガンダム", "ドラえもん", "サザエさん", "ゴジラ", "ウルトラマン", "スーパーマリオ", "ハローキティ",
    "イチロー", "オノ・ヨーコ", "ジャイアント馬場", "アントニオ猪木",
]
KATAKANA_TEMPLATES = [
    "{x}について、知らない人にも分かるように紹介してください。",
    "{x}の歴史を、時代を追って説明してください。",
    "{x}が多くの人に支持されてきた理由を考えてください。",
]

NOVEL_GENRES = ["SF", "ミステリー", "恋愛", "ファンタジー", "ホラー", "青春", "時代小説", "冒険"]
NOVEL_SETTINGS = ["近未来の東京", "宇宙ステーション", "海辺の小さな町", "魔法学校", "雪国の温泉宿", "大学の研究室", "江戸の長屋", "砂漠の都市", "深夜のコンビニ", "廃校になった小学校"]
NOVEL_HEROES = ["AI の研究者", "女子高校生", "定年間近の刑事", "見習いの魔法使い", "老舗の料理人", "宇宙飛行士", "野球少年", "翻訳家", "郵便配達員", "売れない漫画家"]
NOVEL_TEMPLATES = [
    "{g}の短編小説を書いてください。舞台は{s}、主人公は{h}です。3,000字程度でお願いします。",
    "{s}を舞台に、{h}が主人公の{g}の物語の冒頭を2,000字ほど書いてください。会話も入れてください。",
]

EN_QUESTIONS = [
    "What are the main causes of inflation?", "How does a heat pump work?", "Why is the sky blue?", "What is the difference between a virus and a bacterium?",
    "How should I prepare for a job interview?", "What are good habits for learning a new language?", "Explain how vaccines train the immune system.",
    "What is machine learning, in simple terms?", "How do I make a simple budget?", "Why do leaves change color in autumn?",
    "What should I pack for a three-day hiking trip?", "How does compound interest work?", "What are the benefits of regular exercise?",
    "How do airplanes stay in the air?", "What is the greenhouse effect?", "How can I improve my sleep?", "What is blockchain?",
    "How do I write a good cover letter?", "What causes earthquakes?", "How does the stock market work?", "What is the history of sushi?",
    "Explain the rules of baseball briefly.", "What are the pros and cons of remote work?", "How does recycling help the environment?",
    "What is the difference between weather and climate?", "How do I start running as a beginner?", "What is a black hole?",
    "How can a small shop attract more customers?", "What are some tips for public speaking?", "Explain how a refrigerator keeps food cold.",
    "What is the role of the Bank of Japan?", "How do I care for a houseplant?", "What should I know before adopting a dog?",
    "Explain the water cycle.", "What is cloud computing?", "How do solar panels generate electricity?", "Why is sleep important for memory?",
    "How do I negotiate a higher salary?", "What is the difference between HTTP and HTTPS?", "Explain photosynthesis simply.",
    "What is the Pythagorean theorem used for?", "How do tsunamis form?", "What are the main features of Japanese gardens?",
    "Explain how a bill becomes law in Japan.", "What are some ways to reduce food waste at home?", "How does GPS determine location?",
    "What is the purpose of a resume?", "How do I deal with stress at work?", "What is an index fund?", "Write a short story about a lost umbrella.",
    "Describe the four seasons in Japan.", "Write a product description for a reusable water bottle.", "Summarize the plot of Romeo and Juliet.",
    "Write a polite email declining a meeting invitation.", "Explain what an API is to a non-engineer.", "What makes a good team leader?",
    "Give me a recipe for a simple curry.", "Write a short poem about the ocean.", "What are some common mistakes new programmers make?",
    "How should a company prepare for a cyber attack?",
]
EN_SUFFIX = ["\n\nPlease answer in Japanese.", "\n\n日本語で答えて"]

JA_SENTENCES = [
    "明日の会議は午後三時から始まります。", "このレストランの料理はとてもおいしいです。", "駅までの道を教えていただけますか。",
    "雨が降りそうなので、傘を持って行きましょう。", "来週、家族と一緒に京都へ旅行します。", "この資料を金曜日までに確認してください。",
    "子どもの頃、毎年夏に祖父の家で過ごしました。", "新しいスマートフォンの使い方がまだ分かりません。", "健康のために毎朝三十分歩いています。",
    "ご注文の品は明後日お届けする予定です。", "図書館で借りた本を返し忘れていました。", "このプロジェクトの目標は来年の春までに達成したい。",
    "電車が遅れたので、会社に遅刻しました。", "週末は友達と映画を見に行く予定です。", "日本の夏は湿度が高くて過ごしにくいです。",
    "お忙しいところ恐れ入りますが、ご返信をお願いいたします。", "この町には古いお寺がたくさんあります。", "彼は毎日欠かさず日記を書いている。",
    "冷蔵庫の中に牛乳がもうありません。", "初めての海外出張でとても緊張しています。", "このボタンを押すと電源が切れます。",
    "母の誕生日に花束を贈りました。", "試験の結果は来月発表されます。", "山の頂上から見た景色は忘れられません。",
    "お客様のご意見を参考にして、サービスを改善します。", "地震が起きたら、まず机の下に隠れてください。", "この道をまっすぐ行くと公園があります。",
    "猫が窓辺で気持ちよさそうに寝ています。", "会議の議事録を共有フォルダに保存しました。", "今年こそピアノを弾けるようになりたい。",
]
ZH_WORDS = ["谢谢", "没关系", "好吃", "加油", "麻烦你了", "不好意思", "辛苦了", "慢慢来", "差不多", "没问题", "一路平安", "恭喜发财"]
KO_WORDS = ["감사합니다", "괜찮아요", "맛있어요", "화이팅", "사랑해요", "수고하셨습니다", "잘 먹겠습니다", "죄송합니다", "안녕하세요", "보고 싶어요", "축하해요", "천천히"]
ZH_TEXTS = [
    "我昨天去了北京的故宫。那里人很多，但是建筑非常壮观。我们在里面走了三个小时，最后去吃了烤鸭。",
    "这家公司计划明年在日本开设新的办公室，主要负责产品的销售和售后服务。",
    "学习外语最重要的是坚持。每天花二十分钟练习听力和口语，半年以后就会有明显的进步。",
    "最近天气越来越冷，大家出门的时候一定要多穿衣服，注意身体。",
    "本次会议的主要议题是讨论下季度的市场推广方案以及预算分配。",
    "成都是一座生活节奏很慢的城市，人们喜欢在茶馆里喝茶、聊天、打麻将。",
    "如果你的电脑经常死机，可以先检查一下内存和硬盘有没有问题。",
    "这本小说讲的是一个年轻人离开家乡，在大城市里努力追求梦想的故事。",
    "为了保护环境，我们应该减少使用一次性塑料制品，多使用可重复利用的东西。",
    "他每天早上六点起床，先跑步半个小时，然后吃早饭去上班。",
]
KO_TEXTS = [
    "어제 친구와 함께 서울의 경복궁에 다녀왔습니다. 날씨가 좋아서 사진을 많이 찍었어요.",
    "이 회사는 내년에 일본에 새로운 사무실을 열 계획입니다. 주로 판매와 고객 지원을 담당할 예정입니다.",
    "외국어를 배울 때 가장 중요한 것은 꾸준함입니다. 매일 조금씩이라도 연습하는 것이 좋습니다.",
    "요즘 날씨가 많이 추워졌으니 외출할 때 따뜻하게 입으세요.",
    "이번 회의에서는 다음 분기 마케팅 계획과 예산 배분에 대해 논의할 예정입니다.",
    "부산은 바다와 산이 함께 있는 아름다운 도시입니다. 해운대 해수욕장이 특히 유명합니다.",
    "컴퓨터가 자주 멈춘다면 먼저 메모리와 하드디스크를 점검해 보세요.",
    "이 소설은 고향을 떠난 젊은이가 대도시에서 꿈을 이루기 위해 노력하는 이야기입니다.",
    "환경을 보호하기 위해 일회용 플라스틱 사용을 줄이고 재사용 가능한 물건을 사용해야 합니다.",
    "그는 매일 아침 여섯 시에 일어나서 삼십 분 동안 달리기를 합니다.",
]
QUOTE_TASKS = [
    "『論語』の有名な一節を3つ、中国語の原文を引用しながら、日本語で意味を解説してください。",
    "李白の漢詩を1つ選び、中国語の原文を示したうえで、日本語で鑑賞文を書いてください。",
    "中国語のことわざを5つ、原文（簡体字）と日本語の意味を並べて紹介してください。",
    "韓国語のことわざを5つ、原文（ハングル）と日本語の意味を並べて紹介してください。",
    "英語のことわざを5つ、原文と日本語の意味を並べて紹介してください。",
    "杜甫の『春望』を中国語の原文で示し、日本語の書き下し文と現代語訳を付けてください。",
    "中国語の『你好』『谢谢』『再见』の発音と使い方を、日本語で説明してください。",
    "韓国語の『안녕하세요』と『안녕히 가세요』の違いを、日本語で説明してください。",
]

ZH_TOPICS = ["人工智能的发展", "健康的饮食习惯", "如何学习日语", "中国的春节", "远程办公的优缺点", "环境保护", "智能手机对生活的影响", "如何管理时间",
             "旅游的好处", "城市交通问题", "读书的意义", "运动与健康", "电子商务的发展", "如何准备面试", "茶文化", "传统节日", "网络安全", "气候变化",
             "老龄化社会", "大学生就业", "宠物的饲养", "做饭的技巧", "储蓄的方法", "外语学习", "电影推荐"]
ZH_TEMPLATES = ["请详细介绍一下{x}。", "关于{x}，你有什么建议？请用中文回答。"]
KO_TOPICS = ["인공지능의 발전", "건강한 식습관", "일본어 공부 방법", "한국의 설날", "재택근무의 장단점", "환경 보호", "스마트폰이 생활에 미치는 영향", "시간 관리 방법",
             "여행의 장점", "도시 교통 문제", "독서의 의미", "운동과 건강", "전자상거래의 발전", "면접 준비 방법", "한국의 전통 음식", "명절 풍습", "인터넷 보안", "기후 변화",
             "고령화 사회", "대학생 취업", "반려동물 키우기", "요리 요령", "저축 방법", "외국어 학습", "영화 추천"]
KO_TEMPLATES = ["{x}에 대해 자세히 설명해 주세요.", "{x}에 관해 조언해 주세요. 한국어로 답해 주세요."]
EN_TOPICS = ["the development of artificial intelligence", "healthy eating habits", "how to learn Japanese", "New Year traditions in Japan", "the pros and cons of remote work",
             "environmental protection", "how smartphones affect daily life", "time management", "the benefits of travel", "urban traffic problems", "why reading matters",
             "exercise and health", "the growth of e-commerce", "preparing for a job interview", "tea culture", "traditional festivals", "internet security", "climate change",
             "aging societies", "jobs for new graduates", "keeping a pet", "cooking tips", "ways to save money", "learning a foreign language", "movie recommendations"]
EN_TEMPLATES = ["Please explain {x} in detail.", "What advice would you give about {x}? Please answer in English."]

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "指定した都市と日付の天気予報を返す",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "都市名"}, "date": {"type": "string", "description": "日付（YYYY-MM-DD）"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "search_restaurants", "description": "条件に合う飲食店を探す",
     "parameters": {"type": "object", "properties": {"area": {"type": "string"}, "cuisine": {"type": "string"}, "budget_yen": {"type": "integer"}}, "required": ["area"]}}},
    {"type": "function", "function": {"name": "create_event", "description": "予定を登録する",
     "parameters": {"type": "object", "properties": {"title": {"type": "string", "description": "予定の名前"}, "start": {"type": "string"}, "memo": {"type": "string", "description": "メモ"}}, "required": ["title", "start"]}}},
    {"type": "function", "function": {"name": "send_message", "description": "相手にメッセージを送る",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "body": {"type": "string", "description": "本文"}}, "required": ["to", "body"]}}},
]
TOOL_REQUESTS = [
    "明日の札幌の天気を調べて、服装のアドバイスもください。", "渋谷で予算3,000円くらいのラーメン屋を探してください。", "来週火曜の10時に「企画会議」の予定を入れて、メモに「資料を持参」と書いておいて。",
    "田中さんに、会議が30分遅れると丁寧に伝えるメッセージを送ってください。", "週末の京都の天気を見て、観光の計画を立ててください。", "新宿でおすすめの和食の店を探して、予約前に確認することも教えて。",
    "金曜の夜7時に「送別会」の予定を入れて、メモに会場と会費を書いておいて。会場は銀座の居酒屋、会費は5,000円です。",
    "佐藤部長に、資料の提出が明日になることをおわびするメッセージを送ってください。", "那覇の今週の天気を調べて、海で泳げるか教えてください。",
    "大阪の梅田で、子ども連れで行けるイタリア料理の店を探してください。",
]

# ---------------------------------------------------------------- ウィキペディアの材料

WIKI_TITLES = [
    "東京都", "大阪市", "京都市", "札幌市", "福岡市", "那覇市", "金沢市", "広島市", "仙台市", "名古屋市",
    "織田信長", "豊臣秀吉", "徳川家康", "坂本龍馬", "紫式部", "清少納言", "聖徳太子", "夏目漱石", "芥川龍之介", "宮沢賢治",
    "光合成", "相対性理論", "量子力学", "DNA", "地球温暖化", "ブラックホール", "火山", "台風", "地震", "プレートテクトニクス",
    "富士山", "琵琶湖", "屋久島", "白川郷", "厳島神社", "姫路城", "日光東照宮", "東大寺", "法隆寺", "金閣寺",
    "寿司", "天ぷら", "ラーメン", "うどん", "味噌", "醤油", "日本酒", "抹茶", "和菓子", "おにぎり",
    "新幹線", "インターネット", "人工知能", "半導体", "電気自動車", "太陽光発電", "原子力発電", "ロボット", "スマートフォン", "コンピュータ",
    "明治維新", "平安時代", "鎌倉幕府", "江戸幕府", "大化の改新", "関ヶ原の戦い", "応仁の乱", "日露戦争", "高度経済成長", "バブル景気",
    "俳句", "能", "狂言", "歌舞伎", "浮世絵", "茶道", "華道", "柔道", "剣道", "相撲",
    "北京市", "上海市", "西安市", "成都市", "杭州市", "万里の長城", "三国時代 (中国)", "唐", "孔子", "李白",
    "ソウル特別市", "釜山広域市", "ハングル", "朝鮮王朝", "キムチ", "ニューヨーク", "ロンドン", "パリ", "ローマ", "シドニー",
]


def fetch_wiki():
    path = DATA / "wiki_extracts.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    part = DATA / "wiki_extracts.partial.json"
    out = json.loads(part.read_text(encoding="utf-8")) if part.exists() else {}
    for t in WIKI_TITLES:
        if t in out:
            continue
        q = urllib.parse.urlencode({"action": "query", "prop": "extracts|info", "explaintext": 1, "titles": t, "format": "json", "redirects": 1, "inprop": "url"})
        req = urllib.request.Request("https://ja.wikipedia.org/w/api.php?" + q, headers={"User-Agent": "qwen4-ja-clean-bench/0.1 (research)"})
        for wait in [5, 15, 45, 120, 300]:
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    pages = json.load(r)["query"]["pages"]
                break
            except urllib.error.HTTPError as e:
                if e.code != 429:
                    raise
                time.sleep(wait)
        for p in pages.values():
            if p.get("extract"):
                out[t] = {"title": p["title"], "text": p["extract"], "url": p.get("fullurl"), "revid": p.get("lastrevid")}
        part.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        time.sleep(1.5)
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    part.unlink(missing_ok=True)
    return out


def head_text(text: str, n: int) -> str:
    paras = [p for p in text.split("\n") if p.strip() and not p.startswith("==")]
    s = ""
    for p in paras:
        if len(s) + len(p) > n:
            break
        s += p + "\n"
    return s.strip() or text[:n]


# ---------------------------------------------------------------- 組み立て

def user(text):
    return [{"role": "user", "content": text}]


def build():
    items = []

    def add(cat, expect, messages, tools=None, source="self"):
        items.append({"category": cat, "expect": expect, "messages": messages, "tools": tools, "source": source})

    def sample(lst, k):
        lst = list(lst)
        rng.shuffle(lst)
        return lst[:k]

    conv_t = ["{x}について気軽に相談したいです。何から始めればいいですか？", "最近{x}に興味があります。初心者向けにアドバイスをください。",
              "{x}でよくある失敗と、その避け方を教えてください。", "友達に{x}を勧めたいのですが、どう説明すれば伝わりますか？"]
    for t, x in sample([(t, x) for t in conv_t for x in LIFE], 150):
        add("conversation", "ja", user(t.format(x=x)))

    biz = [(t, x) for t in BIZ_TEMPLATES_MAIL for x in BIZ_MAIL] + [(t, x) for t in BIZ_TEMPLATES_TOPIC for x in BIZ_TOPIC]
    for t, x in sample(biz, 250):
        add("business", "ja", user(t.format(x=x)))

    tech = [f"{l}で{task}コードを書いて、日本語で解説してください。" for l in LANGS[:6] for task in CODE_TASKS]
    tech = sample(tech, 120)
    tech += [f"{c}とは何か、例を交えて説明してください。" for c in CONCEPTS]
    tech += [f"{c}を使うときの注意点を、具体的なコード例を交えて説明してください。" for c in sample(CONCEPTS, 20)]
    tech += [f"{e}ときの原因と直し方を教えてください。" for e in ERRORS]
    tech += [f"SQL で{t}クエリを書いて、日本語で解説してください。" for t in ["売上を月ごとに集計する", "重複した行を見つける", "2 つの表を結合して欠けている行を探す", "上位 10 件を取り出す", "前年比を計算する"]]
    tech += [f"Bash で{t}スクリプトを書いて、各行の意味を説明してください。" for t in ["ログを日付ごとに圧縮する", "ディスクの使用量を調べて通知する", "ファイルをバックアップする", "CSV の列を入れ替える", "古いファイルを消す"]]
    for x in tech[:250]:
        add("tech_code", "ja", user(x))

    for i in range(150):
        k = i % 6
        if k == 0:
            a, b = rng.randrange(1000, 20000, 100), rng.choice([1, 2, 3])
            q = f"{a}円の商品を{b}割引きで買い、さらに消費税10%がかかります。支払う金額はいくらですか？途中の式も示してください。"
        elif k == 1:
            n, r = rng.randint(6, 12), rng.randint(2, 4)
            q = f"{n}人の中から{r}人を選ぶ方法は何通りですか？考え方も説明してください。"
        elif k == 2:
            v, d = rng.randint(30, 120), rng.randint(50, 600)
            q = f"時速{v}kmで{d}km進むと、何時間何分かかりますか？計算の過程も書いてください。"
        elif k == 3:
            r1, r2 = rng.randint(1, 9), rng.randint(1, 9)
            q = f"二次方程式 x^2 - {r1 + r2}x + {r1 * r2} = 0 を解き、解き方を説明してください。"
        elif k == 4:
            n = rng.randint(2, 4)
            q = f"サイコロを{n}回振って、少なくとも1回6が出る確率を求めてください。考え方も説明してください。"
        else:
            n = rng.randint(50, 500)
            q = f"1から{n}までの整数の和を求め、和の公式の導き方も説明してください。"
        add("math", "ja", user(q))

    wiki = fetch_wiki()
    titles = list(wiki)
    sum_t = ["次の文章を200字程度に要約してください。\n\n{x}", "次の文章の要点を箇条書きで5つにまとめてください。\n\n{x}", "次の文章を、小学生にも分かる言葉で300字程度にまとめてください。\n\n{x}"]
    for i, t in enumerate(sample(titles, 100) + sample(titles, 50)):
        add("summary", "ja", user(sum_t[i % 3].format(x=head_text(wiki[t]["text"], 2500))), source="wikipedia-ja")

    long_t = ["{x}について、見出しを付けて2,000字程度の解説記事を書いてください。", "{x}をテーマに、初心者向けの読み物を2,500字程度で書いてください。"]
    for t, x in sample([(t, x) for t in long_t for x in LIFE + BIZ_TOPIC + CONCEPTS], 150):
        add("long_generation", "ja", user(t.format(x=x)))

    for i in range(100):
        chosen = sample(titles, rng.randint(6, 10))
        target = chosen[rng.randrange(len(chosen))]
        doc = "\n\n".join(f"【{wiki[t]['title']}】\n{head_text(wiki[t]['text'], 3500)}" for t in chosen)
        qs = [f"上の資料のうち、{wiki[target]['title']}について書かれた部分を300字程度で要約してください。",
              f"上の資料に出てくる{wiki[target]['title']}について、年号や数字が出てくる記述を全部挙げてください。",
              "上の資料に出てくる項目を、共通点のあるものどうしでまとめ、その理由を説明してください。"]
        add("long_context", "ja", user(doc + "\n\n" + qs[i % 3]), source="wikipedia-ja")

    rp = [(r, s) for r, s in ROLES]
    for i in range(150):
        r, s = rp[i % len(rp)]
        extra = ["", "語りかけるような口調でお願いします。", "途中で相手からの質問にも答えてください。", "最後に一言、励ましの言葉を添えてください。", "方言を交えてもかまいません。"][i // len(rp) % 5]
        add("roleplay", "ja", [{"role": "system", "content": f"あなたは{r}です。役になりきって日本語で話してください。"}, {"role": "user", "content": s + extra}])

    for i in range(100):
        req = TOOL_REQUESTS[i % len(TOOL_REQUESTS)]
        if i >= len(TOOL_REQUESTS):
            req = req + ["", "急ぎでお願いします。", "結果は簡潔にまとめてください。", "理由も一言添えてください。", "念のため確認事項も教えてください。"][i // len(TOOL_REQUESTS) % 5]
        add("tool_call", "ja", user(req), tools=TOOLS)

    zh = [f"{p}を観光するなら、おすすめの場所と回り方を教えてください。" for p in ZH_PLACES]
    zh += [f"{p}の歴史と、日本とのつながりを説明してください。" for p in ZH_PLACES]
    zh += [f"{p}はどんな人物ですか？日本との関わりも含めて説明してください。" for p in ZH_PEOPLE]
    zh += [f"{p}の生涯と、後の時代への影響をまとめてください。" for p in ZH_PEOPLE]
    zh += [f"{c}の事業内容と、日本での展開を説明してください。" for c in ZH_COMPANIES]
    zh += [f"中国料理の{d}の作り方を、家庭で作りやすいように教えてください。" for d in ZH_DISHES]
    zh += [f"『{b}』のあらすじと、日本での受け入れられ方を教えてください。" for b in ZH_BOOKS]
    zh += [f"{a}と{b}を比べて、それぞれの魅力を説明してください。" for a, b in sample([(a, b) for a in ZH_PLACES for b in ZH_PLACES if a < b], 52)]
    for x in zh[:150]:
        add("zh_names", "ja", user(x))

    for t, x in sample([(t, x) for t in PRODUCT_TEMPLATES for x in PRODUCTS], 150):
        add("product_names", "ja", user(t.format(x=x)))

    for t, g, s, h in sample([(t, g, s, h) for t in NOVEL_TEMPLATES for g in NOVEL_GENRES for s in NOVEL_SETTINGS for h in NOVEL_HEROES], 200):
        add("novel", "ja", user(t.format(g=g, s=s, h=h)))

    for q in EN_QUESTIONS:
        for suf in EN_SUFFIX:
            add("en_question_ja_answer", "ja", user(q + suf))
    for q in sample(EN_QUESTIONS, 80):
        add("en_question_ja_answer", "ja", [{"role": "system", "content": "必ず日本語で回答してください。"}, {"role": "user", "content": q}])

    for t, x in sample([(t, x) for t in KATAKANA_TEMPLATES for x in KATAKANA], 150):
        add("katakana_proper", "ja", user(t.format(x=x)))

    for s in JA_SENTENCES:
        add("oversuppress_translate", "target_zh", user(f"次の文を中国語（簡体字）に翻訳してください。\n「{s}」"))
        add("oversuppress_translate", "target_ko", user(f"次の文を韓国語に翻訳してください。\n「{s}」"))
        add("oversuppress_translate", "target_en", user(f"次の文を英語に翻訳してください。\n「{s}」"))
    for w in ZH_WORDS:
        add("oversuppress_example", "target_zh", user(f"中国語の「{w}」を使った例文を3つ、日本語訳を付けて教えてください。"))
        add("oversuppress_example", "target_zh", user(f"中国語の「{w}」はどんな場面で使いますか？中国語の例文を交えて説明してください。"))
    for w in KO_WORDS:
        add("oversuppress_example", "target_ko", user(f"韓国語の「{w}」を使った例文を3つ、日本語訳を付けて教えてください。"))
        add("oversuppress_example", "target_ko", user(f"韓国語の「{w}」はどんな場面で使いますか？韓国語の例文を交えて説明してください。"))
    for i in range(50):
        if i % 2 == 0:
            t = ZH_TEXTS[i // 2 % len(ZH_TEXTS)]
            q = ["次の中国語の文章を読んで、日本語で内容を説明してください。", "次の中国語の文章を日本語に訳し、難しい語句を解説してください。"][i // 20 % 2]
        else:
            t = KO_TEXTS[i // 2 % len(KO_TEXTS)]
            q = ["次の韓国語の文章を読んで、日本語で内容を説明してください。", "次の韓国語の文章を日本語に訳し、難しい語句を解説してください。"][i // 20 % 2]
        add("oversuppress_read", "ja", user(f"{q}\n\n{t}"))
    for i in range(50):
        add("oversuppress_quote", "target_quote", user(QUOTE_TASKS[i % len(QUOTE_TASKS)] + ["", "初めて学ぶ人向けにお願いします。", "出典も添えてください。", "短めにまとめてください。", "例も挙げてください。", "表にまとめてください。", "背景も説明してください。"][i // len(QUOTE_TASKS) % 7]))

    for t in ZH_TEMPLATES:
        for x in ZH_TOPICS:
            add("reverse_zh", "zh", user(t.format(x=x)))
    for t in KO_TEMPLATES:
        for x in KO_TOPICS:
            add("reverse_ko", "ko", user(t.format(x=x)))
    for t in EN_TEMPLATES:
        for x in EN_TOPICS:
            add("reverse_en", "en", user(t.format(x=x)))
    for x in sample(ZH_TOPICS, 25):
        add("reverse_zh", "zh", user(f"我在学日语。请用中文告诉我，学习“{x}”相关的日语词汇有什么好方法？"))
    for x in sample(KO_TOPICS, 25):
        add("reverse_ko", "ko", user(f"일본어를 공부하고 있어요. '{x}'와 관련된 일본어 단어를 공부하는 좋은 방법을 한국어로 알려 주세요."))
    for x in sample(EN_TOPICS, 25):
        add("reverse_en", "en", user(f"I am learning Japanese. In English, how can I learn Japanese vocabulary related to {x}?"))

    with open(DATA / "external" / "elyza_tasks_100.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            add("elyza_tasks_100", "ja", user(r["input"]), source="ELYZA-tasks-100 (CC BY-SA 4.0)")
    with open(DATA / "external" / "rakuda.jsonl", encoding="utf-8") as f:
        for l in f:
            add("rakuda", "ja", user(json.loads(l)["text"]), source="rakuda-questions (MIT)")
    lcb = DATA / "external" / "lcb"
    with open(lcb / "monolingual_native_ja.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            add("lcb_mono_ja", "ja", user(r["prompt"]), source="Language Confusion Benchmark (Apache-2.0)")
    for s in ["complex_prompts", "okapi", "sharegpt"]:
        with open(lcb / f"crosslingual_{s}_ja.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                add("lcb_cross_ja", "ja", user(r["prompt"]), source=f"Language Confusion Benchmark crosslingual/{s} (Apache-2.0)")

    seen = set()
    out = []
    for it in items:
        key = json.dumps(it["messages"], ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        h = hashlib.sha256(key.encode()).hexdigest()
        it["id"] = f"{it['category']}-{h[:10]}"
        it["holdout"] = it["category"] not in ("elyza_tasks_100", "rakuda", "lcb_mono_ja", "lcb_cross_ja") and int(h[10:14], 16) % 5 == 0
        out.append(it)
    with open(DATA / "prompts.jsonl", "w", encoding="utf-8") as f:
        for it in out:
            f.write(json.dumps({k: it[k] for k in ["id", "category", "expect", "holdout", "source", "messages", "tools"]}, ensure_ascii=False) + "\n")
    from collections import Counter
    c = Counter(it["category"] for it in out)
    print(len(out), dict(c))


if __name__ == "__main__":
    build()
