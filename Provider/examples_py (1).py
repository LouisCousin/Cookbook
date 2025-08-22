"""
Exemples d'utilisation du module IA Provider
============================================
Exemples pratiques montrant comment utiliser le module dans différents scénarios.
"""

import os
from dotenv import load_dotenv

# Import du module
from stubs import manager, APIError, ProviderManager, BaseProvider

# Charger les variables d'environnement
load_dotenv()


# =============================================================================
# Exemple 1: Utilisation basique avec OpenAI
# =============================================================================

def exemple_openai_simple():
    """Exemple simple avec GPT-4."""
    print("=" * 50)
    print("Exemple 1: Génération simple avec OpenAI")
    print("=" * 50)
    
    try:
        # Obtenir le provider pour GPT-4
        provider = manager.get_provider("gpt-4", os.getenv("OPENAI_API_KEY"))
        
        # Générer une réponse simple
        prompt = "Explique en 3 lignes ce qu'est Python"
        response = provider.generer_reponse(
            prompt,
            temperature=0.5,
            max_tokens=150
        )
        
        print(f"Prompt: {prompt}")
        print(f"Réponse: {response}")
        
    except APIError as e:
        print(f"Erreur API: {e}")
    except Exception as e:
        print(f"Erreur: {e}")


# =============================================================================
# Exemple 2: Conversation avec Anthropic Claude
# =============================================================================

def exemple_claude_conversation():
    """Exemple de conversation avec Claude."""
    print("\n" + "=" * 50)
    print("Exemple 2: Conversation avec Claude")
    print("=" * 50)
    
    try:
        # Obtenir le provider pour Claude
        provider = manager.get_provider("claude-3-opus")  # Clé chargée depuis .env
        
        # Historique de conversation
        messages = [
            {"role": "user", "content": "Bonjour! Je cherche à apprendre la programmation."},
            {"role": "assistant", "content": "Bonjour! C'est fantastique que vous souhaitiez apprendre la programmation. Par quel langage souhaitez-vous commencer?"},
            {"role": "user", "content": "Je ne sais pas, que me conseillez-vous pour débuter?"}
        ]
        
        # Continuer la conversation
        response = provider.chatter(
            messages,
            temperature=0.7,
            max_tokens=300
        )
        
        print("Conversation:")
        for msg in messages:
            print(f"  {msg['role']}: {msg['content'][:50]}...")
        print(f"\nRéponse Claude: {response}")
        
    except APIError as e:
        print(f"Erreur API: {e}")
    except Exception as e:
        print(f"Erreur: {e}")


# =============================================================================
# Exemple 3: Comparaison multi-modèles
# =============================================================================

def exemple_comparaison_modeles():
    """Compare les réponses de différents modèles."""
    print("\n" + "=" * 50)
    print("Exemple 3: Comparaison de modèles")
    print("=" * 50)
    
    prompt = "Écris un haïku sur l'intelligence artificielle"
    
    modeles_a_tester = [
        ("gpt-4", "OPENAI_API_KEY"),
        ("claude-3-opus", "ANTHROPIC_API_KEY"),
        ("gemini-pro", "GOOGLE_API_KEY")
    ]
    
    for model_name, env_key in modeles_a_tester:
        api_key = os.getenv(env_key)
        if not api_key:
            print(f"\n{model_name}: Clé API non configurée ({env_key})")
            continue
        
        try:
            provider = manager.get_provider(model_name, api_key)
            response = provider.generer_reponse(
                prompt,
                temperature=0.8,
                max_tokens=100
            )
            print(f"\n{model_name}:")
            print(response)
            
        except Exception as e:
            print(f"\n{model_name}: Erreur - {e}")


# =============================================================================
# Exemple 4: Utilisation avec fallback
# =============================================================================

def exemple_avec_fallback():
    """Exemple avec gestion de fallback sur un autre modèle."""
    print("\n" + "=" * 50)
    print("Exemple 4: Fallback automatique")
    print("=" * 50)
    
    prompt = "Quelle est la différence entre une liste et un tuple en Python?"
    
    # Liste de modèles par ordre de préférence
    modeles_fallback = ["gpt-4", "claude-3-opus", "gemini-pro"]
    
    response = None
    model_used = None
    
    for model_name in modeles_fallback:
        try:
            print(f"Tentative avec {model_name}...")
            provider = manager.get_provider(model_name)
            response = provider.generer_reponse(
                prompt,
                temperature=0.3,
                max_tokens=200
            )
            model_used = model_name
            break  # Succès, on sort de la boucle
            
        except Exception as e:
            print(f"  Échec: {e}")
            continue
    
    if response:
        print(f"\nRéponse obtenue avec {model_used}:")
        print(response)
    else:
        print("\nAucun modèle disponible!")


# =============================================================================
# Exemple 5: Création d'un provider personnalisé
# =============================================================================

class MockProvider(BaseProvider):
    """Provider de test qui simule des réponses."""
    
    def generer_reponse(self, prompt: str, **kwargs) -> str:
        """Génère une réponse simulée."""
        return f"[Mock] Réponse simulée pour: {prompt[:30]}..."
    
    def chatter(self, messages: list, **kwargs) -> str:
        """Simule une conversation."""
        last_message = messages[-1]['content'] if messages else ""
        return f"[Mock] Réponse à: {last_message[:30]}..."


def exemple_provider_personnalise():
    """Exemple avec un provider personnalisé."""
    print("\n" + "=" * 50)
    print("Exemple 5: Provider personnalisé")
    print("=" * 50)
    
    # Créer un gestionnaire local
    manager_local = ProviderManager()
    
    # Enregistrer le provider personnalisé
    manager_local.register_provider(
        MockProvider,
        ["mock-model-v1", "mock-model-v2"]
    )
    
    # Utiliser le provider personnalisé
    provider = manager_local.get_provider("mock-model-v1", "fake-key")
    
    response = provider.generer_reponse("Test du provider personnalisé")
    print(f"Réponse: {response}")
    
    # Test avec conversation
    messages = [
        {"role": "user", "content": "Premier message"},
        {"role": "assistant", "content": "Réponse"},
        {"role": "user", "content": "Deuxième message"}
    ]
    response = provider.chatter(messages)
    print(f"Conversation: {response}")


# =============================================================================
# Exemple 6: Configuration avancée avec GPT-5
# =============================================================================

def exemple_gpt5_specifique():
    """Exemple avec les paramètres spécifiques de GPT-5."""
    print("\n" + "=" * 50)
    print("Exemple 6: GPT-5 avec paramètres spécifiques")
    print("=" * 50)
    
    try:
        provider = manager.get_provider("gpt-5")
        
        # Test avec différents niveaux de raisonnement
        prompt = "Résous ce problème: Si x + 2y = 10 et 3x - y = 5, trouve x et y"
        
        # Raisonnement minimal (rapide)
        print("Avec reasoning_effort='minimal' (rapide):")
        response_minimal = provider.generer_reponse(
            prompt,
            reasoning_effort="minimal",
            verbosity="low",
            max_tokens=200
        )
        print(response_minimal[:200] + "...")
        
        print("\nAvec reasoning_effort='high' (approfondi):")
        response_high = provider.generer_reponse(
            prompt,
            reasoning_effort="high",
            verbosity="high",
            max_tokens=500
        )
        print(response_high[:300] + "...")
        
    except Exception as e:
        print(f"Erreur: {e}")


# =============================================================================
# Exemple 7: Configuration avancée classique
# =============================================================================

def exemple_configuration_avancee():
    """Exemple avec configuration avancée des paramètres standards."""
    print("\n" + "=" * 50)
    print("Exemple 7: Configuration avancée (modèles classiques)")
    print("=" * 50)
    
    try:
        provider = manager.get_provider("gpt-4")
        
        # Utilisation avec des paramètres avancés
        prompt = "Génère un nom créatif pour une application de gestion de tâches"
        
        # Paramètres pour plus de créativité
        response_creative = provider.generer_reponse(
            prompt,
            temperature=1.2,
            top_p=0.95,
            frequency_penalty=0.5,
            presence_penalty=0.5,
            max_tokens=50
        )
        
        print("Réponse créative:")
        print(response_creative)
        
        # Paramètres pour plus de cohérence
        response_coherent = provider.generer_reponse(
            prompt,
            temperature=0.3,
            top_p=0.5,
            frequency_penalty=0,
            presence_penalty=0,
            max_tokens=50
        )
        
        print("\nRéponse cohérente:")
        print(response_coherent)
        
    except Exception as e:
        print(f"Erreur: {e}")


# =============================================================================
# Exemple 7: Traitement par lots
# =============================================================================

def exemple_traitement_par_lots():
    """Exemple de traitement de plusieurs prompts."""
    print("\n" + "=" * 50)
    print("Exemple 7: Traitement par lots")
    print("=" * 50)
    
    prompts = [
        "Définis le machine learning en une phrase",
        "Quelle est la capitale du Japon?",
        "Calcule 15% de 240"
    ]
    
    try:
        provider = manager.get_provider("gpt-3.5-turbo")  # Modèle plus économique
        
        responses = []
        for i, prompt in enumerate(prompts, 1):
            print(f"\nTraitement {i}/{len(prompts)}: {prompt}")
            response = provider.generer_reponse(
                prompt,
                temperature=0.3,
                max_tokens=50
            )
            responses.append(response)
            print(f"→ {response}")
        
        print(f"\n{len(responses)} réponses générées avec succès!")
        
    except Exception as e:
        print(f"Erreur: {e}")


# =============================================================================
# Exemple 8: Utilisation avec Streamlit (simulé)
# =============================================================================

def exemple_streamlit_simulation():
    """Simule l'utilisation dans une app Streamlit."""
    print("\n" + "=" * 50)
    print("Exemple 8: Simulation Streamlit")
    print("=" * 50)
    
    # Simulation des inputs Streamlit
    class StreamlitSimulation:
        def __init__(self):
            self.model_choice = "gpt-4"
            self.temperature = 0.7
            self.max_tokens = 200
            self.api_key = os.getenv("OPENAI_API_KEY")
            self.prompt = "Comment créer une API REST en Python?"
    
    st = StreamlitSimulation()
    
    print(f"Configuration simulée:")
    print(f"  Modèle: {st.model_choice}")
    print(f"  Temperature: {st.temperature}")
    print(f"  Max tokens: {st.max_tokens}")
    print(f"  Prompt: {st.prompt}")
    
    try:
        # Code qui serait dans l'app Streamlit
        if not st.api_key:
            print("\n⚠️ Veuillez entrer une clé API")
        else:
            print("\n🔄 Génération en cours...")
            
            provider = manager.get_provider(
                model_name=st.model_choice,
                api_key=st.api_key
            )
            
            response = provider.generer_reponse(
                prompt=st.prompt,
                temperature=st.temperature,
                max_tokens=st.max_tokens
            )
            
            print("\n✅ Réponse générée:")
            print(response)
            
    except APIError as e:
        print(f"\n❌ Erreur API: {e}")
        
        # Simulation du fallback
        fallback_models = ["claude-3-opus", "gemini-pro"]
        print(f"\n🔄 Essai avec un autre modèle...")
        # ... (logique de fallback)


# =============================================================================
# Exemple 9: Utilisation des paramètres spécifiques
# =============================================================================

def exemple_parametres_specifiques():
    """Exemple avec les paramètres spécifiques à chaque provider."""
    print("\n" + "=" * 50)
    print("Exemple 9: Paramètres spécifiques par modèle")
    print("=" * 50)
    
    # GPT-4.1 avec max_completion_tokens (converti automatiquement)
    try:
        print("\n1. GPT-4.1 (max_tokens → max_completion_tokens):")
        provider = manager.get_provider("gpt-4.1")
        response = provider.generer_reponse(
            "Écris un haïku",
            max_tokens=50  # Sera converti en max_completion_tokens
        )
        print(f"→ {response}")
    except Exception as e:
        print(f"Erreur GPT-4.1: {e}")
    
    # Claude 4 avec thinking
    try:
        print("\n2. Claude 4 avec mode thinking:")
        provider = manager.get_provider("claude-sonnet-4")
        response = provider.generer_reponse(
            "Résous: Si 2x + 3 = 11, que vaut x?",
            thinking_budget=200,  # Active le mode thinking
            max_tokens=300
        )
        print(f"→ {response}")
    except Exception as e:
        print(f"Erreur Claude 4: {e}")
    
    # GPT-5 avec reasoning_effort
    try:
        print("\n3. GPT-5 avec reasoning_effort:")
        provider = manager.get_provider("gpt-5")
        response = provider.generer_reponse(
            "Analyse les avantages et inconvénients de l'IA",
            reasoning_effort="high",
            verbosity="low",
            max_tokens=400
        )
        print(f"→ {response[:200]}...")
    except Exception as e:
        print(f"Erreur GPT-5: {e}")
    
    # Claude Opus 4.1 (gestion automatique des conflits)
    try:
        print("\n4. Claude Opus 4.1 (suppression auto de top_p):")
        provider = manager.get_provider("claude-opus-4-1-20250805")
        response = provider.generer_reponse(
            "Définis le machine learning",
            temperature=0.5,
            top_p=0.9,  # Sera automatiquement supprimé
            max_tokens=100
        )
        print(f"→ {response}")
    except Exception as e:
        print(f"Erreur Claude Opus 4.1: {e}")


# =============================================================================
# Fonction principale pour exécuter tous les exemples
# =============================================================================

def main():
    """Exécute tous les exemples."""
    print("EXEMPLES D'UTILISATION DU MODULE IA PROVIDER")
    print("=" * 50)
    
    exemples = [
        ("OpenAI Simple", exemple_openai_simple),
        ("Claude Conversation", exemple_claude_conversation),
        ("Comparaison Modèles", exemple_comparaison_modeles),
        ("Avec Fallback", exemple_avec_fallback),
        ("Provider Personnalisé", exemple_provider_personnalise),
        ("GPT-5 Spécifique", exemple_gpt5_specifique),
        ("Configuration Avancée", exemple_configuration_avancee),
        ("Traitement par Lots", exemple_traitement_par_lots),
        ("Simulation Streamlit", exemple_streamlit_simulation),
        ("Paramètres Spécifiques", exemple_parametres_specifiques)
    ]
    
    print("\nExemples disponibles:")
    for i, (nom, _) in enumerate(exemples, 1):
        print(f"  {i}. {nom}")
    
    print("\nPour exécuter un exemple spécifique, décommentez l'appel correspondant")
    print("ou exécutez directement la fonction, ex: exemple_openai_simple()")
    
    # Décommenter pour exécuter les exemples
    # exemple_openai_simple()
    # exemple_claude_conversation()
    # exemple_comparaison_modeles()
    # exemple_avec_fallback()
    exemple_provider_personnalise()  # Celui-ci fonctionne sans clé API
    # exemple_gpt5_specifique()
    # exemple_configuration_avancee()
    # exemple_traitement_par_lots()
    exemple_streamlit_simulation()


if __name__ == "__main__":
    main()