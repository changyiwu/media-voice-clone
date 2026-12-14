<!-- 副本：正本在 media-toolkit 的 lexicon/tts-lexicon.md，請改正本後執行 sync，不要在這裡改。 -->
# 讀音替換表

送進 TTS（或歌曲模型）之前，把「原文」換成念得對的「改寫」。只改送進模型的文字，字幕、劇本、畫面上的字照常寫正確用字。

## 正本與副本

正本在 **media-toolkit** 的 `lexicon/tts-lexicon.md`，用它的 `sync/sync.py` 單向覆蓋到下面六份副本。
不能假設使用者每個 repo 都有，所以**每份都完整、單獨可用**；但**只改正本**，不要在副本上就地改（各專案的 `shared_check.py` 會抓出來）。

| repo | 位置 | 用在 |
|------|------|------|
| media-video-specs | 根目錄 | 02／03 範本的 `generate_narration.py`（Edge-TTS／Kokoro 旁白） |
| media-short-film | 根目錄 | `tools/tts_lexicon.py`：VoxCPM2 台詞、edge-tts 答案卷、挑音聽寫比對 |
| media-voice-clone | 根目錄 | `tts_lexicon.py`：`clone.py`、`dialogue.py`（VoxCPM2 克隆） |
| agent-speak | `skills/speak/` | speak 技能（Edge-TTS 語音回覆；裝成全域技能時跟著複製） |
| media-math-rap | 根目錄 | `scripts/tts_lexicon.py`：`mrv.py lyrics` 產生送唱版歌詞（ACE-Step、Suno 等歌曲模型唱、強制對齊用） |
| media-music-video | 根目錄 | `tools/mv/tts_lexicon.py`：`suno_prep.py` 產生送唱版歌詞（Suno／Music 3 等歌曲模型唱、強制對齊用） |

## 規則

- Edge-TTS 不能用 SSML 指定讀音（`<phoneme>` 無效），VoxCPM2 不支援注音標記，多音字、英文詞念錯只能靠改字。
- 每列一條：`| 原文 | 改寫 | 說明 |`。說明寫正確讀音、出處（哪個 repo、哪支片、哪個引擎）、是否已人耳確認。
- 長的原文先換；同一段文字只換一次，換過的結果不會再被其他條目換。
- 改寫盡量用**同音字**或**補字**（奇數 → 基數、十一少一 → 十一少了一），不要換成意思不同、字數差很多的說法：media-short-film 挑音會拿改寫後的文字比對聽寫。條目寫得越具體越安全，避免誤換其他詞。
- 只有某個引擎會念錯的條目照樣加進正本，說明欄註明引擎（同音字換給別的引擎念通常也對）。
- 內容有 `|` 時寫成 `\|`；要讓前後空白看得出來，可以用反引號包起來（`` `GPT four` ``）。
- 只對某支片生效的條目，在那支片的資料夾放一份同名的 `tts-lexicon.md`（同樣的表格格式），同一個原文以近的為準。
- 找表順序（近的覆蓋遠的）：本專案這份（設了環境變數 `TTS_LEXICON` 就改讀它指的表）→ 工作資料夾往上每一層的同名檔。不再合併其他 repo 的表（各份副本相同）。
- 新增條目後要重生那幾句並實際聽過：改字會改變旁白長度與逐詞時間。media-video-specs 照 GOTCHAS H-4／H-5 處理；media-short-film 已挑好的句子不會自動重挑，要刪掉該片 `work/voice/bv` 裡那句的候選再跑 `voices`。

## 替換表

| 原文 | 改寫 | 說明 |
|---|---|---|
| 奇數 | 基數 | 奇讀 jī（1 聲），Edge-TTS 會念成 qí（media-video-specs 倍數判別法影片，2026-10，已人耳確認） |
| 十一少一 | 十一少了一 | 少讀 shǎo（3 聲），「十比十一少一」會念成 shào（media-video-specs 倍數判別法影片，2026-10，已人耳確認） |
| 八加四乘三 | 八加四乘以三 | 乘讀 chéng，句首「八加四乘三」的「四乘」被念成古文的 sì shèng（media-video-specs 四則運算規則複習影片第 2 頁，Edge-TTS HsiaoChen +35%，2026-10，已人耳確認；同片第 5 頁同一句未回報念錯） |
| GPT-4 | GPT four | 英文型號的數字用英文念（media-video-specs 03 範本，尚未重生旁白試聽） |
| 拚 | 拼 | 讀 pīn。繁體常用「拚」，轉簡體不會換字，模型會念錯（media-short-film 饒舌對決〈微積分之戰〉「拚身價」，YuE2、ACE-Step、Music 3，2026-11，修正後待人耳確認） |
| 一路 | 移路 | 「一路」的一在四聲前變調讀 yí（2 聲），Edge-TTS 念成 yī（media-video-specs〈用標準分解式求最大公因數與最小公倍數〉第 2 頁「一路除下去」，HsiaoChen −10%，2026-11，已人耳確認）。「統一路」這類以「一」結尾的詞接「路」會被誤換，遇到再加更長的條目蓋過 |
| 研究 | 研舊 | 究在台灣讀 jiù（4 聲），Ming-3.0-TTS 念成 jiū（1 聲）（media-short-film〈畢達哥拉斯的三個正方形〉S2「和門徒一起研究數」，2026-11，已人耳確認） |
| 一格一格數 | 一格一格暑 | 數（動詞，數數）讀 shǔ（3 聲），Ming-3.0-TTS 念成 shù（4 聲）（media-short-film〈畢達哥拉斯的三個正方形〉S6，2026-11，已人耳確認）。其他「數」當動詞的句子遇到念錯再加具體條目，不要整個「數」字替換 |
| 這一行 | 這一杭 | 行（列）讀 háng，怕念成 xíng。「一行人」讀 xíng，所以不換「一行」本身，只換寫得出前後文的詞（移植自上游 shanshiba-workflow 的 pron_guard 規則，上游用 Ming 克隆聲音，2026-11；本表四個 repo 都尚未人耳確認） |
| 每一行 | 每一杭 | 同「這一行」（上游 pron_guard 規則，尚未人耳確認） |
| 多一行 | 多一杭 | 同「這一行」（上游 pron_guard 規則，尚未人耳確認） |
| 長出 | 掌出 | 長讀 zhǎng，上游 Ming-3.0-TTS 念成 cháng（上游 pron_guard 規則，2026-11，尚未人耳確認）。「比……長出一截」讀 cháng，遇到再加更長的條目蓋過 |
| 背誦 | 備誦 | 背讀 bèi，上游 Ming-3.0-TTS 念成 bēi（上游 pron_guard 規則，2026-11，尚未人耳確認） |
| 背熟 | 備熟 | 同「背誦」（上游 pron_guard 規則，尚未人耳確認）。「背了」「背起來」也可能是 bēi（背書包），不整個換 |
| 槓桿 | 槓敢 | 桿讀 gǎn（3 聲），上游 TTS 念錯（上游 shanshiba-workflow 的 pron_guard 規則（上游 87a8e1f，2026-12），尚未人耳確認） |
| 傍晚 | 棒晚 | 傍讀 bàng（4 聲），上游 TTS 念成「旁晚」（上游 shanshiba-workflow 的 pron_guard 規則（上游 87a8e1f，2026-12），尚未人耳確認） |
| 凸出 | 圖出 | 凸在台灣讀 tú（2 聲，教育部辭典），上游 TTS 念成高平的 tū（上游 shanshiba-workflow 的 pron_guard 規則（上游 87a8e1f，2026-12），尚未人耳確認） |
| 凸起 | 圖起 | 同「凸出」（上游 pron_guard 規則，尚未人耳確認） |
| 凸向 | 圖向 | 同「凸出」（上游 pron_guard 規則，尚未人耳確認） |
| 松柏 | 松博 | 柏在台灣讀 bó（2 聲），上游 Ming-3.0-TTS 念成 bǎi，Suno 唱歌也踩過（上游 shanshiba-workflow 的 pron_guard 規則（上游 87a8e1f，2026-12），尚未人耳確認） |
| 柏樹 | 博樹 | 同「松柏」（上游 pron_guard 規則，尚未人耳確認） |
| 柏油 | 博油 | 同「松柏」（上游 pron_guard 規則，尚未人耳確認） |
| 穿幫 | 穿邦 | 幫讀 bāng，上游 TTS 念成 bān（鼻音不對）（上游 shanshiba-workflow 的 pron_guard 規則（上游 87a8e1f，2026-12），尚未人耳確認） |
| 門閂 | 門栓 | 閂讀 shuān（上游 shanshiba-workflow 的 pron_guard 規則（上游 87a8e1f，2026-12），尚未人耳確認） |
| 裁併 | 裁並 | 併讀 bìng（4 聲），上游 H3 念成 pìn（上游 shanshiba-workflow 的 pron_guard 規則（上游 87a8e1f，2026-12），尚未人耳確認） |
| 採購 | 採夠 | 購讀 gòu（4 聲）（上游 shanshiba-workflow 的 pron_guard 規則（上游 87a8e1f，2026-12），尚未人耳確認） |
| 朝聞道 | 招聞道 | 《論語》「朝聞道，夕死可矣」的朝讀 zhāo（1 聲），怕念成 cháo（上游 shanshiba-workflow 的 pron_guard 規則（上游 87a8e1f，2026-12），尚未人耳確認） |
| 暴虎馮河 | 暴虎平河 | 馮讀 píng（2 聲）（上游 shanshiba-workflow 的 pron_guard 規則（上游 87a8e1f，2026-12），尚未人耳確認） |
| 道之以 | 導之以 | 《論語・為政》「道之以政」「道之以德」的道通「導」，讀 dǎo（3 聲）（上游 shanshiba-workflow 的 pron_guard 規則（上游 87a8e1f，2026-12），尚未人耳確認） |
| 括號 | 瓜號 | 括讀 guā（ㄍㄨㄚ，教育部辭典），歌曲模型多照大陸音唱成 kuò（media-math-rap〈十字交乘法〉Suno v6 G-funk 4 版，2026-11，使用者聽出；修正後待人耳確認） |
| 係數 | 系數 | 係讀 xì（ㄒㄧˋ），歌曲模型會唱成 jì（ㄐㄧˋ，「係鞋帶」的音）（media-math-rap〈配方法〉Suno v6 男聲 trap 4 版全錯，2026-11，使用者聽出；修正後待人耳確認） |
| 倒數 | 導數 | 倒數（reciprocal）在台灣數學讀 ㄉㄠˇ ㄕㄨˋ（導數），ElevenLabs 念成 dào（media-video-specs〈2-3-2-正比與反比〉第 5 幕「倒數倍」、〈2-4-2-解一元一次不等式〉第 5 幕，2026-11～12，已人耳確認；2026-12-14 由「倒數倍」放寬成「倒數」）。「倒數計時」「倒數第」讀 dào shǔ，下面兩條原樣保留、不被換掉 |
| 倒數計時 | 倒數計時 | 讀 ㄉㄠˋ ㄕㄨˇ（countdown），原樣保留，擋住上一條「倒數 → 導數」（長的先換、換過不再換） |
| 倒數第 | 倒數第 | 「倒數第二」讀 ㄉㄠˋ ㄕㄨˇ，原樣保留，擋住「倒數 → 導數」 |
| 和固定 | 河固定 | 加法的「和」讀 hé（河），ElevenLabs 念成 hàn（media-video-specs〈2-3-2-正比與反比〉第 7 幕，2026-11，已人耳確認） |
| 最長 | 最常 | 長（長度）讀 cháng，pypinyin 猜成 zhǎng，怕歌曲模型照著唱（media-math-rap〈畢氏定理〉mrv.py poly 抓到，預防性改寫；Suno v6 改寫後使用者試聽定案，未改前沒試過）。「最長大」這類 zhǎng 的詞遇到再加更長的條目蓋過 |
| 這麼長 | 這麼常 | 同「最長」（media-math-rap〈畢氏定理〉，Suno v6 改寫後使用者試聽定案）。「還長」也該讀 cháng，但會跟「長出」（還長出來）搶字，不收，遇到寫進作品的讀音替換 |
| 拿尺量 | 拿尺涼 | 量（測量）讀 liáng，pypinyin 猜成 liàng（media-math-rap〈畢氏定理〉mrv.py poly 抓到，預防性改寫；Suno v6 改寫後使用者試聽定案）。名詞「數量、量角器」的量不換 |
| 重心 | 眾心 | 重讀 zhòng（4 聲），歌曲模型有幾句唱錯音，逐句聽寫聽成「中心」（media-math-rap〈三角形的三心〉Suno v6 男聲 jazz hop，2026-12，使用者聽出；作品已用原寫法定案，修正後待人耳確認）。「語重心長」「注重心理」的重也讀 zhòng，換了不影響 |
