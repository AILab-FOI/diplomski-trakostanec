# Otkrivanje nepravilnosti u radu uređaja

Ovaj repozitorij sadrži programski kod razvijen u sklopu diplomskog rada **„Otkrivanje nepravilnosti u radu uređaja primjenom industrijskih senzora i metoda strojnog učenja”**.

Repozitorij predstavlja klon osobnog razvojnog repozitorija autora, pripremljen za predaju i pohranu u fakultetskom repozitoriju.

Izvorni razvojni repozitorij autora dostupan je na poveznici:

https://github.com/VilimTrakos/masters-thesis-code

## Opis

Sustav koristi podatke industrijskog senzora za analizu rada motora ventilatora. Nad prikupljenim vremenskim zapisima oblikuju se klizni prozori i značajke koje se koriste za treniranje i primjenu LightGBM modela.

## Sadržaj repozitorija

Repozitorij uključuje:

* skripte za pripremu podataka i treniranje modela,
* modele za klasifikaciju naponske razine i detekciju nepravilnosti,
* aplikaciju za primjenu modela nad novim podacima,
* skriptu za evaluaciju rezultata,
* Node-RED tok za dohvat i prosljeđivanje senzorskih podataka.

## Korištene tehnologije

* Python
* LightGBM
* NumPy
* MQTT
* Node-RED
* JSON zapis podataka

## Pokretanje

Instalacija potrebnih Python paketa:

```bash
pip install -r requirements.txt
```

Primjena modela (uživo, nad dolaznim MQTT porukama):

```bash
python model_implementation/interface.py
```

Za rad bez MQTT brokera, nad prethodno snimljenim zapisima:

```bash
python model_implementation/interface.py --replay <datoteka.jsonc>
```

Evaluacija modela na testnom skupu (reproducira rezultate iz poglavlja 10):

```bash
python model_implementation/evaluate.py \
    --model-dir model_implementation_25_5/ \
    --test-file 25_5/Combined_test_data.jsonc
```

## Napomena

Kod je izrađen za potrebe diplomskog rada i prilagođen je korištenoj fizičkoj izvedbi sustava, senzoru, načinu snimanja podataka i prikupljenim skupovima podataka. 
Promjena položaja senzora, uvjeta snimanja ili vrste uređaja može zahtijevati novo prikupljanje podataka i ponovno treniranje modela.
