# CausalTwin — poora project simple Hinglish mein

*SNH'26 · AI track · Problem SNH-AI-01. Status: 2 Dec 2026. Saare numbers repo ke `results/` folder se hain.*

---

## 1. Problem kya hai? (ek line mein)

Factory ki machines pe bahut saare sensors hote hain. Aaj ke AI tools bolte hain: **"Ye machine fail hone wali hai, 82% chance."** Lekin operator ko do aur sawaal ka jawab chahiye:

1. **Kyun** fail ho rahi hai?
2. **Kaunsa chhota sa change** karun ki failure ruk jaaye?

Normal AI (jaise SHAP, correlation) sirf yeh bata sakta hai ki kaunsa sensor failure ke saath *saath-saath* upar jaata hai. Lekin **saath-saath chalna ≠ wajah hona**.

**Example:** Garmi mein fan tez chalta hai, aur garmi mein hi motor zyada garam hoti hai aur machine fail hoti hai. Data dekhoge to lagega "fan current badha = failure badha". Lekin fan ko kam karne se kuch nahi hoga, kyunki asli wajah garmi aur motor ka load hai. Is fan ko hum **decoy (dhokebaaz sensor)** bolte hain.

CausalTwin yahi fark pakadta hai: **kaun asli wajah hai, kaun sirf dikhawa.**

---

## 2. CausalTwin kya hai?

Ek **"causal digital twin"** — matlab machine ka ek computer wala jodidaar (twin), jo sirf pattern nahi, **cause-and-effect** samajhta hai.

Yeh 4 kaam karta hai:

| Kaam | Simple matlab |
|---|---|
| **Cause dhoondhna** | Sensor data se graph banata hai: kaunsi cheez kisko kitni der baad affect karti hai |
| **What-if** | "Load 10% kam karun to kya hoga?" — machine ko chhuye bina jawab |
| **Smallest fix** | Sabse chhota change jo failure ko aadha kar de, problem statement ke format mein |
| **Bharosa (confidence)** | Har jawab ke saath range: "50% kam hoga, 41–53% ke beech" |

Asli output aisa dikhta hai:

> *"Load ko 10% kam karne se failure ka chance 50% kam hoga (18.9% → 9.4%), jabki fan current badalne se lagbhag koi fayda nahi."*

---

## 3. Yeh kaam kaise karta hai? (bina code ke)

### Step 1 — Data
- **Apni simulated machine:** humne khud ek machine banayi jiska asli cause-effect hum jaante hain. Isme jaan-boojhkar traps daale: garmi (confounder), fan (decoy), ek bekaar sensor, aur beech mein machine ka badal jaana (coolant kamzor ho jaata hai). Kyunki sach humein pata hai, hum check kar sakte hain ki AI sahi hai ya nahi. **Har jagah "SIMULATED" likha hai.**
- **AI4I 2020:** asli public dataset, 10,000 machines.
- **Tennessee Eastman:** chemical plant ka famous industry benchmark, 52 sensors.

### Step 2 — Cause dhoondhna (PCMCI)
Ek statistical method jo har sensor ke liye poochta hai: "Kya iska asar tab bhi bachta hai jab baaki sab cheezon ka asar hata do?" Fan ka asar garmi hata dene ke baad **gayab** ho jaata hai → decoy pakda gaya. Motor ka asar **bachta** hai → asli cause.

Phir yeh 100 baar thode alag data pe dohraya jaata hai (bootstrap). Jo link 90%+ baar aaye, sirf usi pe bharosa.

### Step 3 — Twin banana
Mile hue graph pe ek simple model fit hota hai: "load 1 unit badha to motor kitna garam, motor garam to bearing pe kitna stress, stress se failure ka chance kitna."

### Step 4 — Fix dhoondhna
Har control (load, coolant, spindle speed) ko 0.5% ke steps mein ghuma ke dekhta hai: sabse chhota change kaunsa hai jo failure aadha kar de.

### Step 5 — Khud ko check karna
Har recommendation ko simulated machine pe **sach mein chala ke** dekhte hain. Predicted vs asli: 3 points ke andar.

---

## 4. Hamari khaas features (jo baaki teams ke paas nahi)

Kam se kam 5 aur teams yahi problem kar rahi hain. "Decoy pakdo + smallest fix" ab sabke paas hai. **Humara fark yeh hai:**

### ⭐ Feature 1: Head-to-head — hamari salaah sach mein kaam karti hai, naapa hua
200 nayi machines. Har method ne ek change chuna, machine ne result diya:

| Method | Failure kitna kam hua (average) | Sabse best lever chuna |
|---|---|---|
| Correlation | 0% (har baar decoy chuna) | 0 / 200 |
| Granger | 33% | 10 / 200 |
| SHAP (aaj ka popular "explainable AI") | 21% | 60 / 200 |
| **CausalTwin** | **46%** | **200 / 200** |

- SHAP ki salaah maanne se **24 machines pe failure badh gaya**. CausalTwin ne 600 runs mein ek baar bhi nuksaan nahi kiya.
- **Imaandari:** badli hui machine (regime 2) pe Granger ne bhi barabar kiya. Aur humari machine simple (linear) hai, jo humare model ke favour mein hai. Isliye humne ek **non-linear machine** pe bhi test kiya: wahan bhi 89/100 best lever, kabhi nuksaan nahi.

### ⭐ Feature 2: Agla test kaunsa karein? (Next-best experiment)
Kabhi data se decide nahi ho sakta (jaise garmi ka sensor hi na ho). Tab CausalTwin **chhota safe experiment** design karta hai: change ko on-off-on-off karo, taaki mausam jaisi cheezein cancel ho jaayein.

- Decoy wala test: 10 mein se 8 baar decoy ko jhoota sabit kiya, **ek baar bhi galti se sach nahi bola**.
- **Kaunsa test pehle?** Factory ka time keemti hai. CausalTwin us lever ko test karta hai jis pe fix tika hai. 6,000 steps ke test ke baad target se doori: **4.9 points**, jabki baari-baari sab test karo to 7.1, random karo to 8.8, kuch na karo to 12.8.

### ⭐ Feature 3: Plant badal gaya? Alarm + "kahan badla"
Machine time ke saath badalti hai (part ghisa, coolant kamzor). Twin ka har equation apni agli value predict karta hai. Jo equation galat hone lage, wahi jagah badli hai.

- 100 badalti machines: **99 pakdi**, median 149 steps mein, aur **98 mein sahi jagah bataayi** (motor ka garam hona).
- Sirf failure-indicator dekhne wala monitor: 100 mein se sirf **2** pakda.
- Alarm ke baad twin dobara seekhta hai aur batata hai kaunse purane fix ab bekaar hain: coolant wala fix 51% ka vaada karta tha, ab sirf 27% deta hai — naya twin bolta hai 28%. ✔
- **Imaandari:** aadhe size ka chhota badlaav sirf 37/100 pakda. Ek CUSUM option 69/100 pakadta hai.

### ⭐ Feature 4: Asli data pe bhi check
- **AI4I 2020 (real):** jo machines fail ho rahi thi, unme se **282 / 287** ka fix mila, jo published rules pe bhi sahi nikla. Correlation wala "torque kam karo" sirf 109 theek karta.
- **Tennessee Eastman (52 sensors, 12 faults):** asli wajah top 3 mein 7/12 baar. Sabse zor se chillaane wale sensor wala rule sirf 4/12. (Imaandari: "pehla alarm" wale rule ke barabar hai, usse behtar nahi.)

### ⭐ Feature 5: Ek failure ki kahaani
Kisi ek failure ke liye: "Agar 20 steps pehle load 10% kam kiya hota to kya bach jaata?" Twin ne kaha 48%, asli simulation mein 49%. Operator ke liye post-mortem.

### ⭐ Feature 6: Scale
- 100 sensors tak naapa. Live hisse (what-if, fix) **70 ms se kam** — app fast rehta hai.
- Bhaari hissa (cause dhoondhna) 100 sensors pe 19 minute, ek CPU core pe, ek baar offline.
- Zyada sensors = zyada galat links by chance. False-discovery-rate control se precision 0.33 → 0.97.

---

## 5. App mein kya dikhta hai?

Live: causaltwin.onrender.com (free hosting, pehli baar 1–2 min lag sakta hai)

- **Pehli screen (Operator view):** failure risk, **ek kaam karo** (jaise "load 10% kam karo", range ke saath), kyun, aur **kya mat chhuo** (decoy). Plus apna cost daalo aur dekho kitna bachega.
- **Upar 4 numbers:** best lever 200/200, CausalTwin vs SHAP failure cut, alarm 99/100, AI4I 282/287.
- **6 tabs = problem statement ke 6 outputs:** Causal engine · Dynamic graph + alarm · What-if · Recommendation · Confidence + next experiment · Demo data.

---

## 6. Impact kya hai? (judges ke liye)

1. **Galat fix pe paisa barbaad nahi:** SHAP jaisi tools 100 mein se ~12 baar aisa change bolti hain jo failure badha deta hai. CausalTwin ne 600 mein se 0 baar.
2. **Kam downtime, kam change:** sabse chhota fix → production kam disturb.
3. **Factory ka time bachata hai:** agar data confuse hai, to sirf wahi test karo jo decision badle.
4. **Purane fix pe andha bharosa nahi:** plant badla to alarm, aur kaunsa fix ab bekaar.
5. **Bharosa:** har jawab ke saath range aur "kyun". Operator black box pe nahi, samjhaane wale twin pe chalta hai.
6. **Sasta:** koi GPU nahi, koi LLM nahi, sab CPU pe.

**Rupees mein:** app ka cost panel aapke numbers leta hai (ek failure ka kharcha, setting badalne ka kharcha) aur bachat dikhata hai. Default numbers sirf example hain, asli nahi.

---

## 7. Hum kya NAHI claim karte (imaandari = taakat)

- Humari main machine **simulated** hai. Asli factory pe test nahi hua.
- Model **linear** hai. Non-linear machine pe size ka error 1 se 6 points ho jaata hai.
- **Hidden cause** (jo sensor hi nahi hai) ho to fix ka size 17 points tak galat ho sakta hai. Isliye experiment wala feature hai.
- Chhota plant-badlaav aksar miss hota hai (37/100).
- Tennessee Eastman pe "pehla alarm" rule ke barabar, usse aage nahi.

Ek rival team ne bhi apni kamiyan khul ke likhi hain. Judges imaandari expect karenge. Humne har claim teen baar stress test kiya aur galat claims sudhare.

---

## 8. Kitna test hua?

- 42 automatic tests
- 3 stress rounds (nayi machines, kam data, double noise, non-linear machine)
- App ke har button/slider ko 337 baar chalaya: 0 errors
- 30 log ek saath app khole: 30/30 chala
- Har merge ke baad saare main results dobara chala ke check kiye: bilkul same aaye

---

## 9. Abhi kya baaki hai?

- ❗ **Deck (PPT) — mandatory.** Bina iske submission reject ho sakta hai.
- ❗ **5 min video.**
- Render deploy check karo (repo private karne ke baad).
- 6 Dec subah repo **public** karo.
- Form ke texts (problem ≤2000, solution ≤4000 characters).

---

## 10. 30-second pitch (yaad kar lo)

> "Aaj ka AI batata hai machine fail hogi. CausalTwin batata hai **kaunsa chhota change usse sach mein rokega**, kitna pakka hai, aur jab data confuse ho to **kaunsa test karein**. 200 machines pe humari salaah ne failure 46% kam kiya, SHAP ne 21%, aur SHAP ne 24 machines pe failure badha diya. Plant badle to humara alarm 99/100 pakadta hai aur batata hai kahan badla. Asli AI4I data pe 287 mein se 282 machines ka fix. Sab CPU pe, koi GPU nahi."
