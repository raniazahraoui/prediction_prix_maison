# ==============================================================================
# 🏠 TEST DU MODÈLE DE PRÉDICTION DE PRIX EN LOCAL
# ==============================================================================

import torch
import torch.nn as nn
import numpy as np
import joblib
from sklearn.datasets import fetch_california_housing

# ==============================================================================
# 1️⃣ DÉFINITION DU MODÈLE (identique à l'entraînement)
# ==============================================================================
class HousePriceModel(nn.Module):
    def __init__(self, input_size=8):
        super(HousePriceModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(32, 16),
            nn.ReLU(),
            
            nn.Linear(16, 1)
        )
    
    def forward(self, x):
        return self.network(x)

# ==============================================================================
# 2️⃣ CHARGEMENT DU MODÈLE ET DU SCALER
# ==============================================================================
print("🔄 Chargement du modèle et du scaler...\n")

# Charger le modèle
model = HousePriceModel(input_size=8)
model.load_state_dict(torch.load('best_house_price_model.pth', map_location='cpu'))
model.eval()
print("✅ Modèle chargé: best_house_price_model.pth")

# Charger le scaler
scaler = joblib.load('scaler.save')
print("✅ Scaler chargé: scaler.save")

# ==============================================================================
# 3️⃣ FONCTION DE PRÉDICTION
# ==============================================================================
def predict_price(features):
    """
    Prédit le prix d'une maison
    
    Args:
        features: liste ou array de 8 valeurs [MedInc, HouseAge, AveRooms, 
                  AveBedrms, Population, AveOccup, Latitude, Longitude]
    
    Returns:
        prix prédit en $100k
    """
    # Normalisation
    features = np.array(features).reshape(1, -1)
    features_scaled = scaler.transform(features)
    
    # Conversion en tensor
    features_tensor = torch.tensor(features_scaled, dtype=torch.float32)
    
    # Prédiction
    with torch.no_grad():
        prediction = model(features_tensor)
    
    return prediction.item()

# ==============================================================================
# 4️⃣ EXEMPLE 1 : PRÉDICTION AVEC DES DONNÉES DU DATASET
# ==============================================================================
print("\n" + "="*70)
print("📊 EXEMPLE 1 : Test avec des données réelles du dataset")
print("="*70)

# Charger le dataset pour avoir des exemples
data = fetch_california_housing()
feature_names = data.feature_names

# Prendre quelques exemples aléatoires
np.random.seed(42)
indices = np.random.choice(len(data.data), 5, replace=False)

for i, idx in enumerate(indices, 1):
    real_features = data.data[idx]
    real_price = data.target[idx]
    predicted_price = predict_price(real_features)
    error = abs(predicted_price - real_price)
    error_pct = (error / real_price) * 100
    
    print(f"\n🏠 Maison {i}:")
    print(f"   Caractéristiques:")
    for name, value in zip(feature_names, real_features):
        print(f"      • {name:12s}: {value:.2f}")
    print(f"\n   💰 Prix réel:   ${real_price:.3f}k (${real_price*100:.0f})")
    print(f"   🤖 Prix prédit: ${predicted_price:.3f}k (${predicted_price*100:.0f})")
    print(f"   📊 Erreur:      ${error:.3f}k ({error_pct:.1f}%)")

# ==============================================================================
# 5️⃣ EXEMPLE 2 : PRÉDICTION AVEC TES PROPRES DONNÉES
# ==============================================================================
print("\n" + "="*70)
print("🏡 EXEMPLE 2 : Prédiction avec tes propres valeurs")
print("="*70)

# Exemple de maison personnalisée
# [MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]
custom_house = [
    3.5,    # MedInc: Revenu médian (en $10k)
    25.0,   # HouseAge: Âge de la maison
    5.5,    # AveRooms: Nombre moyen de pièces
    1.2,    # AveBedrms: Nombre moyen de chambres
    1500.0, # Population: Population du quartier
    3.0,    # AveOccup: Occupation moyenne
    34.05,  # Latitude
    -118.25 # Longitude (Los Angeles)
]

predicted_price = predict_price(custom_house)

print(f"\n🏠 Maison personnalisée:")
print(f"   Caractéristiques:")
for name, value in zip(feature_names, custom_house):
    print(f"      • {name:12s}: {value:.2f}")
print(f"\n   🤖 Prix prédit: ${predicted_price:.3f}k (${predicted_price*100:.0f})")

# ==============================================================================
# 6️⃣ MODE INTERACTIF : ENTRE TES PROPRES VALEURS
# ==============================================================================
print("\n" + "="*70)
print("🎮 MODE INTERACTIF : Entre tes propres valeurs")
print("="*70)

def interactive_prediction():
    print("\nEntre les caractéristiques de la maison (ou 'q' pour quitter):\n")
    
    try:
        med_inc = input("1️⃣  Revenu médian ($10k) [ex: 3.5]: ")
        if med_inc.lower() == 'q':
            return False
        med_inc = float(med_inc)
        
        house_age = float(input("2️⃣  Âge de la maison (années) [ex: 25]: "))
        ave_rooms = float(input("3️⃣  Nombre moyen de pièces [ex: 5.5]: "))
        ave_bedrms = float(input("4️⃣  Nombre moyen de chambres [ex: 1.2]: "))
        population = float(input("5️⃣  Population du quartier [ex: 1500]: "))
        ave_occup = float(input("6️⃣  Occupation moyenne [ex: 3.0]: "))
        latitude = float(input("7️⃣  Latitude [ex: 34.05]: "))
        longitude = float(input("8️⃣  Longitude [ex: -118.25]: "))
        
        features = [med_inc, house_age, ave_rooms, ave_bedrms, 
                   population, ave_occup, latitude, longitude]
        
        predicted = predict_price(features)
        
        print(f"\n{'='*50}")
        print(f"🏠 PRÉDICTION")
        print(f"{'='*50}")
        print(f"💰 Prix estimé: ${predicted:.3f}k")
        print(f"💵 Soit environ: ${predicted*100:.0f}")
        print(f"{'='*50}\n")
        
        return True
        
    except ValueError:
        print("❌ Erreur: Entre des nombres valides!")
        return True
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

# Lancer le mode interactif
print("\n💡 Conseils pour les valeurs:")
print("   • MedInc: 2-8 (revenu en $10k, ex: 3.5 = $35,000)")
print("   • HouseAge: 1-52 ans")
print("   • AveRooms: 3-10 pièces")
print("   • AveBedrms: 0.5-3 chambres")
print("   • Population: 500-5000 personnes")
print("   • AveOccup: 1.5-6 personnes")
print("   • Latitude: 32-42 (Californie)")
print("   • Longitude: -124 à -114 (Californie)")

while True:
    if not interactive_prediction():
        break
    
    retry = input("\n🔄 Faire une autre prédiction? (o/n): ")
    if retry.lower() != 'o':
        break

print("\n✨ Merci d'avoir utilisé le prédicteur de prix !")
print("="*70)