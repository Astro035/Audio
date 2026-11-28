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
pip install -r SKILL_DIR/scripts/requirements.txt   # yo‘q bo‘lsa
```
Ish papkasi tanla (masalan `work/`). Natija fayllarini foydalanuvchi ocha oladigan joyga yoz.

## 1. Aniqlash

```bash
python SKILL_DIR/scripts/detect.py SAHIFA_YOKI_PAPKA [...] -o work [--rtl]
```
- `--rtl` — yaponcha manga (o‘ngdan chapga o‘qiladi). Manhwa/webtoon uchun qo‘yma.
- Har sahifa uchun chiqaradi:
  - `work/<sahifa>/preview_NN.png` — raqamlangan qutilar (yashil = ishonchli, to‘q sariq =
    shubhali, ko‘k ingichka = topilgan bubble chegarasi). Chap va tepada **asl piksel**
    koordinatalari bo‘yicha o‘lchov chizg‘ichi bor. Uzun webtoon bir nechta tile'ga bo‘linadi.
  - `work/<sahifa>/sheet_NN.png` — har bir hududning kattalashtirilgan kesmasi: asl matnni
    shu yerdan o‘qi, preview'dagi kichik harflarni taxmin qilma.
  - `work/job.json` — barcha sahifalar va hududlar skeleti.

## 2. Ko‘rib chiqish va tarjima (eng muhim qism)

Har bir sahifaning **hamma** preview va sheet rasmlarini Read bilan ko‘r. Keyin `job.json`ni tahrirla:

1. **Noto‘g‘ri topilganlarni** (chiziqlar, soch, fon naqshi — matn emas) `"skip": true` qil.
2. **Topilmay qolgan matnni** qo‘sh — ayniqsa SFX (katta, qiyshiq, rangli harflar), rasm ustidagi
   oq yozuvlar, juda kichik izohlar. Yangi hudud: `{"id": N, "bbox": [x,y,w,h], "uz": "…", "type": "sfx"}`.
   Detektor asl harflardan 2+ marta katta yozuvni o‘zi `sfx` deb belgilaydi — tekshir.
   Koordinatani preview chizg‘ichidan ol; SFX uchun bbox'ni **mo‘l** qil (kontur/obvodkasi ham
   to‘liq ichida qolsin) — aks holda asl harflarning chetlari qolib ketadi.
3. Bitta bubble ikki qutiga bo‘linib qolgan bo‘lsa — birini skip qil, ikkinchisining bbox'ini
   ikkalasini qamraydigan qilib kengaytir. Ikkita bubble bitta qutiga tushgan bo‘lsa — ikkiga ajrat.
4. Har bir hududga `"en"` (asl matn — keyin tekshirish uchun) va `"uz"` (tarjima) yoz.

Tarjima qoidalari — batafsil `references/uzbek-style.md`da (birinchi marta albatta o‘qi). Qisqasi:
- Lotin yozuvi, joriy imlo: **oʻ, gʻ** (yoki o‘ g‘), tutuq belgisi **ʼ** (maʼno, taʼlim). Oddiy
  `o'` yozsang ham skript to‘g‘rilaydi.
- So‘zma-so‘z emas, qahramon gapiradigandek jonli so‘zlashuv tili. Sen/siz — munosabatga qarab.
- O‘zbekcha odatda inglizchadan 20–40% uzun: bubble kichik bo‘lsa, ma’noni saqlab **qisqaroq**
  ifoda tanla. Juda mayda shrift — eng ko‘p uchraydigan sifat muammosi.
- Ismlar, joy nomlari, -san/-nim/-ssi kabi qo‘shimchalar asliday qoladi (foydalanuvchi boshqacha
  demasa). Butun bob bo‘ylab bir xil atamalarni ishlat.
- Asl matn KATTA HARFDA bo‘lsa (manga odatida), `"uppercase": true` qo‘y.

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
python SKILL_DIR/scripts/render.py work/job.json --preview
```
- Natija: `job.json`dagi har sahifaning `"output"` yo‘li (standart `work/out/<nom>_uz.<ext>`),
  asl format va o‘lcham saqlanadi.
- `--preview` — natijani ko‘rish uchun tile'lar (`work/out/previews/...`).
- `--debug` — matn sig‘diriladigan hudud chegarasini binafsha chiziq bilan ko‘rsatadi.
- `--only <sahifa_nomi>` — faqat bitta sahifani qayta chizish.
- Konsolda har hudud uchun ishlatilgan shrift o‘lchami chiqadi; `!` yoki `~` belgisi — matn
  sig‘madi / juda kichraydi: tarjimani qisqartir yoki `text_box` kengaytir.

## 4. Sifat nazorati (o‘tkazib yuborma)

Natija tile'larini Read bilan ko‘rib chiq. Tekshir:
- Asl yozuvdan qoldiq yo‘qmi (nuqtalar, harf chetlari, SFX obvodkasi)?
- Matn bubble ichida, chetlarga tegmayapti, o‘qiladigan o‘lchamdami (asl matndan keskin kichik emasmi)?
- Imlo: oʻ/gʻ to‘g‘ri chiqqanmi, so‘z noto‘g‘ri bo‘g‘inga bo‘linmaganmi?
- Bubble kontur chizig‘i yoki rasm buzilmaganmi?

Muammo bo‘lsa `job.json`ni tuzatib, `--only` bilan qayta chiz. Odatda 1–2 aylanish yetadi.

## 5. Topshirish

Tayyor rasmlarni foydalanuvchiga ber (fayl yuborish vositasi bo‘lsa — u bilan). Qisqa hisobot:
nechta sahifa/hudud, qaysilar qo‘lda tuzatildi, nima qoldi (masalan, "3-sahifadagi katta SFX
asliday qoldirildi, yoniga tarjima qo‘shildi"). Bir nechta sahifa bo‘lsa, ixtiyoriy ravishda
ZIP qilib ber. `job.json`ni saqlab qo‘y — keyingi tuzatishlar uchun kerak bo‘ladi.

## Cheklovlar va maslahatlar

- Detektor OCR modeli emas, klassik usul: oq/bir xil rangli bubble'dagi matnni yaxshi topadi,
  rasm ustidagi stilize yozuvlar va SFX'ni ko‘pincha o‘tkazib yuboradi — ularni qo‘lda qo‘shasan.
- `inpaint` murakkab fon (skrintone, detalli rasm)da biroz xira dog‘ qoldirishi mumkin. Katta SFX
  uchun ko‘pincha eng chiroylisi: aslini qoldirish (`"erase": "none"`) va yoniga kichikroq
  o‘zbekcha tarjima qo‘yish (`text_box` bilan bo‘sh joyga), scanlation'larda shunday qilinadi.
- Juda uzun webtoon (10 000+ px) ham ishlaydi; preview'lar avtomatik bo‘linadi.
- Kirill yozuvi so‘ralsa: `uz`ga kirillcha yoz; kerakli harf (ҳ, қ, ғ, ў) shriftda bo‘lmasa skript
  o‘zi DejaVu kabi zaxira shriftga o‘tadi.
- Mualliflik huquqi: foydalanuvchi o‘z ehtiyoji uchun tarjima qilayotgan sahifalar bilan ishlaymiz;
  rasmlarni tashqi servisga yuklama.
