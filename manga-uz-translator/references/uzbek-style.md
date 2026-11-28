# O‘zbekcha manga tarjimasi: uslub qo‘llanmasi

Bu fayl tarjima sifatini oshirish uchun. Asosiy g‘oya: o‘quvchi tarjimani emas, qahramonning
o‘zbekcha gapirayotganini his qilishi kerak.

## 1. Imlo

- Rasmiy lotin alifbosi. `oʻ gʻ` — U+02BB (ʻ), tutuq — U+02BC (ʼ): `maʼno, taʼlim, sanʼat, eʼlon`.
  Chizishda skript ularni `‘ ’` ga almashtiradi (shriftlarda chiroyliroq chiqadi) — bu normal.
- `sh, ch, ng` — ikki harf, bo‘g‘inda ajratilmaydi.
- Katta harfda: `OʻZBEK`, `GʻALABA` (apostrof harfdan keyin qoladi).
- Tinish belgilari: `...` (ellipsis), `?!`, `—` (tire, uzun). Inglizcha `"…"` qo‘shtirnoq o‘rniga
  `«…»` yoki `"…"` — sahifa bo‘ylab bir xil.

## 2. Ohang va murojaat

| Ingliz/asl kontekst | O‘zbekcha |
|---|---|
| do‘stlar, tengdoshlar, dushmanga | **sen** |
| kattalar, notanish, ustoz, boshliq | **siz** |
| hurmat bilan qirol/xo‘jayinga | **Siz / janob(i oliylari) / xo‘jayin** |
| `-san, -kun, -chan, -sama, -nim, -ssi, hyung, noona, senpai, sensei` | asliday qoldir (`Naruto-kun`, `hyung`) — muxlislar shuni kutadi |

Bir qahramon kimgadir bir marta "sen" desa, munosabat o‘zgarmaguncha shunday qolsin.

## 3. Jonli so‘zlashuv namunalari

| Inglizcha | Quruq tarjima (yomon) | Jonli (yaxshi) |
|---|---|---|
| What the hell?! | Bu nima jahannam?! | Bu nimasi?! / Nima balo?! |
| Are you okay? | Siz yaxshimisiz? | Yaxshimisan? / Tinchmisan? |
| Let's go! | Keling, boraylik! | Ketdik! |
| Shut up! | Og‘zingizni yoping! | Jim bo‘l! / O‘chir ovozingni! |
| No way... | Hech qanday yo‘l... | Bo‘lishi mumkin emas... / Yo‘g‘-e... |
| Damn it! | La’nati u! | La’nat! / Jin ursin! |
| I'll kill you! | Men sizni o‘ldiraman! | O‘ldiraman seni! |
| Thank you. | Sizga rahmat aytaman. | Rahmat. |
| Hey! | Hey! | Hoy! / Ey! |
| Huh? | Huh? | A? / Nima? |
| Tch. | Tch. | Tch. / Hm. |
| Wait! | Kuting! | To‘xta! / Shoshma! (sen) — Kuting! (siz) |
| Meanwhile... | Shu vaqtning o‘zida... | Bu orada... |
| The next day | Keyingi kun | Ertasi kuni |

## 4. Uzunlikni boshqarish

O‘zbekcha qo‘shimchalar tufayli matn uzayadi. Bubble kichik bo‘lsa:
- ortiqcha olmoshlarni tashla: "Men seni sevaman" → "Seni sevaman";
- qisqa sinonim tanla: "hozirning o‘zida" → "hozir", "nima uchun" → "nega";
- ikki gapni bittaga birlashtir, takrorni olib tashla.
Ma’no va his-tuyg‘u (kinoya, hazil, g‘azab) saqlanishi shart — qisqartirish ma’noni o‘zgartirmasin.

## 5. SFX (tovush effektlari)

Ko‘pchiligining o‘zbekcha tovushga taqlid so‘zi bor:

| SFX | O‘zbekcha variant |
|---|---|
| BOOM / KABOOM | GUMM! / GURS! |
| CRASH | TARS! / CHIRS! |
| BANG (o‘q) | TARAQ! / PAQ! |
| SLAM | TARS! |
| THUD | GUP! / DUP! |
| WHOOSH | VISHSH! / VUSH! |
| SLASH | SHART! / SHIRT! |
| KNOCK KNOCK | TAQ-TAQ |
| DRIP | TOMCH |
| GRR | GRRR |
| BA-DUMP (yurak) | DUK-DUK |
| SIGH | UH... |
| GASP | HAH! |
| GIGGLE / HEHE | HI-HI |
| *silence* / … | JIM-JIT... |

Katta, rasmga chizilgan SFX'ni o‘chirish rasmni buzishi mumkin; bunday holda aslini qoldirib,
yoniga kichik o‘zbekcha variant qo‘yish ham qabul qilingan uslub.

## 6. Shrift tanlash

- `dialogue` (Comic Neue Bold) — standart: klassik komiks yozuvi, KATTA harfda ayniqsa yaxshi.
- `hand` (Pangolin) — yumshoq qo‘lyozma; kichik harfli manhwa/webtoon dialoglari uchun.
- `sfx` (Bangers) — baqiriq, SFX, sarlavha; avtomatik KATTA harf.
- Baqiriq bubble'lari (tishli/yulduzsimon) uchun `font: "sfx"` va `uppercase: true`.
- Pichirlash / kichik bubble — `max_size` ni kamaytir.
