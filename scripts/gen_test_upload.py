import csv
import random
from datetime import date, timedelta

random.seed(42)

complaints = [
    ("Credit card","Billing dispute","Banque Atlas","Facturation frauduleuse : des achats que je n'ai jamais effectues apparaissent sur ma carte. J'ai contacte le service client sans reponse depuis 3 semaines. Contact : karim.benali@email.com ou 06 12 34 56 78.","Fraudulent charges on my card, I never made these purchases. Customer service never replies since 3 weeks.","high"),
    ("Credit card","Billing dispute","Banque Atlas","Double prelevement de 89.99 EUR sur ma carte bleue ce mois-ci. Le service client dit que le remboursement prendra 30 jours.","Duplicate charge of $89.99 on my statement this month, refund promised in 30 days.","medium"),
    ("Credit card","Interest rate","Credit Express","Taux d'interet applique deux fois superieur au taux contractuel sur mon credit renouvelable.","Interest rate applied is double the contracted rate on my revolving credit.","high"),
    ("Checking or savings account","Fund availability","Banque Atlas","Mon virement de 15 000 EUR n'est toujours pas disponible apres 10 jours ouvres. Je suis travailleur independant, c'est critique pour payer mes fournisseurs.","My wire transfer of $15,000 still not available after 10 business days. I'm self-employed, critical to pay suppliers.","high"),
    ("Checking or savings account","Account closure","Banque Atlas","La banque a ferme mon compte sans preavis ni explication. Mes documents et mon courrier ont disparu.","Bank closed my account without notice or explanation. My documents disappeared.","medium"),
    ("Checking or savings account","Overdraft fees","Credit Express","Frais de decouvert exorbitants : 45 EUR par jour pendant 3 semaines pour un decouvert de 120 EUR.","Exorbitant overdraft fees: $45/day for 3 weeks on a $120 overdraft.","high"),
    ("Mortgage","Payment processing","ImmoCredit","Ma mensualite de credit immobilier prelevee deux fois ce mois. La banque refuse de me rembourser et me menace de signaler a la Banque de France.","My mortgage payment was debited twice this month. Bank refuses refund and threatens credit bureau report.","high"),
    ("Mortgage","Escrow","ImmoCredit","L'escrow account n'a pas ete alimente pendant 8 mois et maintenant on me reclame 12 000 EUR de charges improvues.","Escrow account was not funded for 8 months and now they demand $12,000 in unexpected charges.","high"),
    ("Mortgage","Payment processing","ImmoCredit","Prelevement refuse par erreur le mois dernier alors que mon compte etait provisionne. Penalites de retard injustifiees.","Payment wrongly declined last month despite sufficient funds. Unjustified late fees.","medium"),
    ("Debt collection","Collection practices","RecouvPro","L'agence de recouvrement m'appelle 8 fois par jour au travail et a contacte mon employeur. C'est du harcelement.","Collection agency calls me 8 times a day at work and contacted my employer. This is harassment.","high"),
    ("Debt collection","Validation","RecouvPro","Je conteste cette dette : je n'ai jamais recu de mise en demeure ni de decompte detaille comme l'exige la loi.","I dispute this debt: never received the required written notice or itemized statement.","medium"),
    ("Personal loan","Fees","Credit Express","Frais caches sur mon pret personnel : le TAEG affiche ne correspond pas au contrat signe.","Hidden fees on my personal loan: advertised APR does not match the signed contract.","medium"),
    ("Personal loan","Payment processing","Credit Express","Mon remboursement anticipe refuse alors que la loi me le permet. Des penalites de 3% ont ete prelevees.","Early repayment refused though legally allowed. 3% penalty was charged.","medium"),
    ("Student loan","Balance","EduBank","Mon solde etudiant a augmente de 4 000 EUR alors que j'ai paye regulierement pendant 2 ans.","My student loan balance grew by $4,000 despite regular payments for 2 years.","high"),
    ("Student loan","Deferment","EduBank","Ma demande de report pour chomage a ete ignoree et j'ai recu des relances de recouvrement.","My unemployment deferment request was ignored and I received collection notices.","medium"),
    ("Vehicle loan","Repossession","AutoCredit","Ma voiture a ete saisie sans ordonnance ni notification alors que j'etais a jour de mes paiements.","My car was repossessed without court order or notice while I was current on payments.","high"),
    ("Vehicle loan","Billing dispute","AutoCredit","Facturation erronee : le pret affiche un montant restant du superieur au prix du vehicule neuf.","Billing error: remaining loan balance exceeds the new vehicle price.","medium"),
    ("Credit reporting","Incorrect info","ScoreCheck","Mon score de credit contient une erreur : une facture de 2 500 EUR marquee impayee alors que je l'ai reglee.","My credit report contains an error: a $2,500 bill marked unpaid though I paid it.","medium"),
    ("Credit reporting","Identity theft","ScoreCheck","Je suis victime d'usurpation d'identite : des credits ont ete souscrits a mon nom. La banque refuse de me communiquer les documents.","I'm a victim of identity theft: loans were taken in my name. Bank refuses to share documents.","high"),
    ("Money transfer","Transfer delay","PayQuick","Mon virement international de 8 000 EUR envoye il y a 15 jours n'est toujours pas arrive. Aucun suivi possible.","My international wire of $8,000 sent 15 days ago never arrived. No tracking possible.","high"),
    ("Money transfer","Fees","PayQuick","Frais de change caches : j'ai envoye 5 000 EUR, le beneficiaire a recu 4 300 EUR sans explication.","Hidden exchange fees: I sent $5,000, recipient got $4,300 with no explanation.","medium"),
    ("Prepaid card","Funds","PayQuick","Le solde de ma carte prepayee a disparu apres une mise a jour de l'application. 600 EUR perdus.","Balance on my prepaid card disappeared after an app update. $600 lost.","high"),
    ("Banking services","Customer service","Banque Atlas","Le service client ne repond jamais : 20 appels, 10 emails, aucune reponse depuis 2 mois. Situation urgente.","Customer service never answers: 20 calls, 10 emails, no reply for 2 months. Urgent situation.","medium"),
    ("Banking services","Branch closure","Banque Atlas","Ma banque a ferme l'agence de mon quartier sans alternative, je suis une personne agee sans acces internet.","My bank closed my neighborhood branch with no alternative. I'm elderly with no internet access.","medium"),
    ("Investment","Fees","InvestPro","Frais de gestion non communiques : 2% par an preleves en cachette sur mon portefeuille depuis 3 ans.","Undisclosed management fees: 2%/year silently deducted from my portfolio for 3 years.","high"),
    ("Investment","Misrepresentation","InvestPro","Le conseiller m'a vendu un produit a risque presente comme 'sans risque garanti'. J'ai perdu 30% de mon epargne.","Advisor sold me a risky product presented as 'guaranteed risk-free'. I lost 30% of savings.","high"),
    ("Insurance","Claim denial","AssurPlus","Mon sinistre habitation de 45 000 EUR refuse sans motif clair apres 4 mois d'attente. Expertise baclee.","My $45,000 home claim denied without clear reason after 4 months. Botched assessment.","high"),
    ("Insurance","Premium increase","AssurPlus","Prime d'assurance multipliee par 2 sans sinistre ni justification. Resiliation menacee si je conteste.","Insurance premium doubled with no claim or justification. Threatened with cancellation if I contest.","medium"),
    ("Credit card","Rewards","Banque Atlas","Mes points de fidelite ont ete effaces sans preavis lors du changement de programme. Valeur estimee 800 EUR.","My loyalty points were wiped without notice during a program change. Estimated value $800.","low"),
    ("Checking or savings account","ATM","Credit Express","Le distributeur a debite mon compte sans distribuer d'especes, 500 EUR. Releve fait le jour meme.","ATM debited my account without dispensing cash, $500. Statement made same day.","medium"),
    ("Mortgage","Escrow","ImmoCredit","Erreur de calcul d'escrow : je paie 300 EUR/mois de trop depuis l'achat. La banque refuse le remboursement.","Escrow miscalculation: I overpay $300/month since purchase. Bank refuses refund.","medium"),
    ("Debt collection","Validation","RecouvPro","Dette deja prescrite reclamee par cette agence. J'ai envoye la preuve, ils continuent les appels.","Statute-barred debt being collected. I sent proof, they keep calling.","high"),
]

products = ["Credit card","Checking or savings account","Mortgage","Debt collection","Personal loan","Student loan","Vehicle loan","Credit reporting","Money transfer","Prepaid card","Banking services","Investment","Insurance"]
issues_map = {
 "Credit card":["Billing dispute","Interest rate","Rewards"],
 "Checking or savings account":["Fund availability","Account closure","Overdraft fees","ATM"],
 "Mortgage":["Payment processing","Escrow"],
 "Debt collection":["Collection practices","Validation"],
 "Personal loan":["Fees","Payment processing"],
 "Student loan":["Balance","Deferment"],
 "Vehicle loan":["Repossession","Billing dispute"],
 "Credit reporting":["Incorrect info","Identity theft"],
 "Money transfer":["Transfer delay","Fees"],
 "Prepaid card":["Funds"],
 "Banking services":["Customer service","Branch closure"],
 "Investment":["Fees","Misrepresentation"],
 "Insurance":["Claim denial","Premium increase"],
}
companies = ["Banque Atlas","Credit Express","ImmoCredit","RecouvPro","EduBank","AutoCredit","ScoreCheck","PayQuick","InvestPro","AssurPlus"]
generic_texts = [
    "Question generale sur les conditions de mon compte, aucun litige.",
    "Demande de modification de mes coordonnees bancaires.",
    "Information sur les frais de tenue de compte.",
    "General question about account fees, no dispute.",
    "Request to update my contact details.",
    "Asking about my credit card benefits program.",
]

rows = []
d0 = date(2025, 10, 1)
for i, (prod, issue, comp, fr, en, hint) in enumerate(complaints):
    for j in range(3):
        txt = fr if (i + j) % 2 == 0 else en
        if (i + j) % 5 == 0:
            txt += " Merci de me recontacter sur mon portable 06 98 76 54 32."
        if (i + j) % 7 == 0:
            txt += f" Email: client{i + j}@exemple.fr"
        rows.append({
            "Date received": (d0 + timedelta(days=random.randint(0, 140))).isoformat(),
            "Product": prod,
            "Issue": issue,
            "Company": comp,
            "Consumer complaint narrative": txt,
            "State": random.choice(["IDF", "ARA", "NAQ", "PACA", "OCC", "GES"]),
        })
for k in range(30):
    p = random.choice(products)
    rows.append({
        "Date received": (d0 + timedelta(days=random.randint(0, 140))).isoformat(),
        "Product": p,
        "Issue": random.choice(issues_map.get(p, ["General"])),
        "Company": random.choice(companies),
        "Consumer complaint narrative": random.choice(generic_texts),
        "State": random.choice(["IDF", "ARA", "NAQ"]),
    })

random.shuffle(rows)
out = r"C:\Users\malak\Desktop\test_reclamations.csv"
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(out, len(rows), "lignes")
