---
name: manga-uz-translator
description: Manga, manhwa, manhua va komiks rasmlaridagi inglizcha (yoki boshqa tildagi) yozuvlarni o‘chirib, o‘rniga o‘zbekcha tarjimani to‘g‘ridan-to‘g‘ri rasmning o‘ziga joylab beradi (scanlation / typesetting). Speech bubble, narration box, SFX — hammasi uchun. Foydalanuvchi manga/manhwa/komiks sahifasi, bob (chapter) rasmlari, webtoon lentasi yuborsa va uni o‘zbekchaga tarjima qilish, "o‘zbekchalashtirish", "yozuvlarini o‘zbekcha qilib ber", "translate this manga page to Uzbek", "typeset", "clean and redraw" desa — albatta shu skillni ishlat, hatto "manga" so‘zi aytilmagan bo‘lsa ham (masalan, shunchaki bubble'li rasm tashlab "o‘zbekcha qil" desa).
---

# Manga / Manhwa → O‘zbekcha (rasm ichida)

Maqsad: foydalanuvchi bergan sahifa(lar)dagi asl yozuvni tozalab, o‘rniga tabiiy o‘zbekcha
tarjimani o‘sha joyga, o‘sha uslubda chizib, tayyor rasm fayl(lar)ini qaytarish.

Ish ikki qismga bo‘lingan, chunki har biri boshqa narsada kuchli:
- **Skriptlar** (OpenCV + Pillow) — yozuv joyini topish, bubble shaklini aniqlash, o‘chirish,
  matnni bubble ichiga sig‘dirib chizish. Bu piksel-aniq ish, ko‘z bilan qilib bo‘lmaydi.
- **Sen** — asl matnni o‘qish (crop varaqlaridan), kontekstga qarab tarjima qilish,
  detektor xatolarini tuzatish, natijani ko‘rib sifatini tekshirish.

Skript yo‘llari: `SKILL_DIR/scripts/…` (SKILL_DIR — shu fayl turgan papka).

## 0. Tayyorgarlik

```bash
pip install -r SKILL_DIR/scripts/requirements.txt   # yo‘q bo‘lsa (~100 MB, internetdan model yuklamaydi)
```
`rapidocr_onnxruntime` (OCR) o‘rnatilgan bo‘lsa, detektor matnni **o‘zi o‘qiydi** — bu eng tez yo‘l.
U bo‘lmasa, klassik detektor ishlaydi va matnni sheet rasmlardan o‘zing o‘qiysan (sekinroq).

## 1. Aniqlash va o‘qish (bitta buyruq)

```bash
python SKILL_DIR/scripts/detect.py KIRISH [...] -o work [--rtl]
```
- KIRISH: rasm(lar), papka yoki **PDF** (sahifalar asl sifatda ajratiladi).
- `--rtl` — yaponcha manga (o‘ngdan chapga). Manhwa/webtoon uchun qo‘yma.
- Natija:
  - `work/en.txt` — **hamma matn ro‘yxati**: `## sahifa` sarlavhalari va `id: INGLIZCHA MATN`.
    Belgilar: `[SKIP: ...]` — reklama/suv belgisi, avtomatik o‘tkazib yuborilgan;
    `[?]` — OCR ishonchsiz; `[??]` — o‘qilmagan qator; `[free]` — bubble topilmagan.
  - `work/<sahifa>/sheet_NN.png` — faqat `[?]` hududlarning kattalashtirilgan kesmasi.
  - `work/<sahifa>/overview.png` — butun sahifa kichik ko‘rinishda, raqamlangan qutilar bilan.
  - `work/job.json` — to‘liq ma’lumot (koordinatalar va h.k.).

## 2. Tarjima

1. `en.txt`ni o‘qi (Read). OCR so‘z orasidagi bo‘shliqlarni ba’zan yutadi (`MISSALVIN`) —
   kontekstdan tushunarli, rasm ochishga hojat yo‘q.
2. **Faqat** `sheet_*.png` larni ko‘r (`[?]`/`[??]` hududlar). Butun sahifalarni ochma —
   vaqt va tokenning asosiy qismi rasm ko‘rishga ketadi.
3. Gap o‘rtasidan boshlangan yoki chala tugagan matn bo‘lsa (OCR qatorni butunlay o‘tkazib
   yuborgan), o‘sha hududni `overview.png` yoki kesma bilan tekshir.
4. `work/uz.txt` yoz — `en.txt` bilan bir xil tuzilma:
   ```
   ## page_01
   3: To'xta!
   4: -                     <- "-" = o'tkazib yubor (SFX, logotip, matn emas)
   7: Tushunaman. {"stroke": 3, "max_size": 40}      <- oxirida JSON = qo'shimcha sozlama
   +15: Gumm! {"bbox": [690,1370,330,150], "type": "sfx", "erase": "inpaint"}  <- yangi hudud
   ```
   Hamma hududni yozish shart emas: avtomatik SKIP'lar SKIP bo‘lib qoladi.
5. `python SKILL_DIR/scripts/apply_uz.py work/job.json work/uz.txt`

Asl matn KATTA harfda bo‘lsa, tarjima ham avtomatik KATTA harf bilan chiziladi.
Detektor topmagan yozuv (ko‘pincha rasm ustidagi SFX) kerak bo‘lsa — `overview.png`dan
koordinatani olib, `+id:` bilan qo‘sh.

Tarjima qoidalari — batafsil `references/uzbek-style.md`da (birinchi marta albatta o‘qi). Qisqasi:
- Lotin yozuvi, joriy imlo: **oʻ, gʻ** (yoki o‘ g‘), tutuq belgisi **ʼ** (maʼno, taʼlim). Oddiy
  `o'` yozsang ham skript to‘g‘rilaydi.
- So‘zma-so‘z emas, qahramon gapiradigandek jonli so‘zlashuv tili. Sen/siz — munosabatga qarab.
- O‘zbekcha odatda inglizchadan 20–40% uzun: bubble kichik bo‘lsa, ma’noni saqlab **qisqaroq**
  ifoda tanla.
- Ismlar, joy nomlari, -san/-nim/-ssi kabi qo‘shimchalar asliday qoladi (foydalanuvchi boshqacha
  demasa). Butun bob bo‘ylab bir xil atamalarni ishlat; keyingi boblar uchun avvalgi `uz.txt`ga qara.

Foydali qo‘shimcha maydonlar (to‘liq ro‘yxat `render.py` boshida):

| maydon | qachon |
|---|---|
| `type`: `bubble` / `free` / `sfx` / `caption` | avtomatik topilgan turni to‘g‘rilash |
| `erase`: `fill` / `inpaint` / `box` / `none` | `fill` — bir xil rangli fon; `inpaint` — rasm ustidagi yozuv; `box` — butun qutini bo‘yash; `none` — asl SFX'ni qoldirib, yoniga tarjima qo‘shish |
| `text_box` | matn yoziladigan joyni qo‘lda berish (bubble topilmaganda, SFX uchun) |
| `font`: `dialogue` (Comic Neue Bold, standart) / `hand` (Pangolin, yumshoq qo‘lyozma — kichik harfli manhwa uchun) / `sfx` (Bangers) / fayl yo‘li | baqiriq va SFX uchun `sfx` |
| `color`, `stroke`, `stroke_color` | oq matn qora fonda, rangli SFX, obvodka |
| `size` / `max_size` | shrift o‘lchamini qat’iy belgilash yoki chegaralash. Standart: dialog uchun asl yozuv o‘lchamiga yaqin, SFX uchun qutiga sig‘adigan eng katta o‘lcham |
| `angle` | qiyshiq SFX (gradus, soat mili teskarisiga) |
| `"\n"` matn ichida | qatorni majburan bo‘lish |

## 3. Chizish

```bash
python SKILL_DIR/scripts/render.py work/job.json
```
- Natija: `work/out/<nom>_uz.<ext>` (asl format va o‘lcham).
- `--only <sahifa_nomi>` — bitta sahifani qayta chizish; `--debug` — matn hududi chegarasi.
- Konsolda `!` — matn sig‘madi, `~` — juda kichrayib sig‘di.

## 4. Sifat nazorati — faqat belgilangan joylar

`render.py` shubhali hududlarni o‘zi belgilaydi (sig‘madi, asl o‘lchamdan ancha kichik,
rasm ustida inpaint qilingan) va `work/out/qa/<sahifa>_qa_NN.png` ga **oldin | keyin**
kesmalarini yig‘adi. **Faqat shu QA rasmlarni ko‘r.** Ko‘p bo‘lsa, birlashtirib bitta-ikkita
rasmga sig‘dir. Tuzatish: `uz.txt`da tarjimani qisqartir yoki `{"text_box": [x,y,w,h]}`
qo‘sh → `apply_uz.py` → `render.py --only sahifa`.

Belgilanmagan hududlarni tekshirish shart emas. Foydalanuvchi alohida so‘rasa yoki skript
yangi turdagi sahifaga birinchi marta ishlatilayotgan bo‘lsa — 1–2 sahifani kichik
ko‘rinishda ko‘rib chiqish yetarli.

## 5. Topshirish

Natijani foydalanuvchiga ber: kirish PDF bo‘lsa — PDF qilib (Pillow: `save_all=True`), plus
ZIP'dagi JPG'lar. Qisqa hisobot: nechta sahifa/hudud, nima o‘tkazib yuborildi (SFX, reklama),
nima qo‘lda tuzatildi. `uz.txt`ni saqlab qo‘y — tuzatishlar va keyingi boblar atamalari uchun.

## Cheklovlar va maslahatlar

- OCR italik qo‘l yozuvidagi ba’zi qatorlarni o‘qiy olmaydi (`[??]`) — sheet'dan o‘qiysan.
- Katta badiiy SFX odatda asliday qoldiriladi (`-`); kerak bo‘lsa `+id` bilan
  `"erase": "inpaint"` yoki `"erase": "none"` + yoniga `text_box`.
- `inpaint` murakkab fonda biroz xira dog‘ qoldirishi mumkin.
- Kirill yozuvi so‘ralsa: `uz`ga kirillcha yoz; kerakli harf shriftda bo‘lmasa skript zaxira
  shriftga o‘tadi.
- Mualliflik huquqi: foydalanuvchi o‘z ehtiyoji uchun tarjima qilayotgan sahifalar bilan ishlaymiz;
  rasmlarni tashqi servisga yuklama.
