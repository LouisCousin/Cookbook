"""
Application Streamlit - Interface IA Multi-Modèles
==================================================
Interface utilisateur pour interagir avec différents modèles d'IA
via le module ia_provider unifié.
"""

import streamlit as st
import os
from datetime import datetime
from typing import Optional, List, Dict

# Import du module IA Provider
try:
    from stubs import manager, APIError, UnknownModelError
except ImportError:
    st.error("Module ia_provider non trouvé. Assurez-vous que stubs.py est dans le même dossier.")
    st.stop()


# =============================================================================
# Configuration de la page
# =============================================================================

st.set_page_config(
    page_title="IA Multi-Modèles",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
    <style>
    .stButton > button {
        width: 100%;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }
    .error-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)


# =============================================================================
# Initialisation de la session
# =============================================================================

def init_session_state():
    """Initialise les variables de session."""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'conversation_mode' not in st.session_state:
        st.session_state.conversation_mode = False
    if 'last_model' not in st.session_state:
        st.session_state.last_model = None
    if 'api_keys' not in st.session_state:
        st.session_state.api_keys = {}
    if 'generation_count' not in st.session_state:
        st.session_state.generation_count = 0


init_session_state()


# =============================================================================
# Fonctions utilitaires
# =============================================================================

def get_model_provider_name(model_name: str) -> str:
    """Retourne le nom du provider pour un modèle donné."""
    if model_name.startswith(('gpt', 'o1', 'o3')):
        return 'OpenAI'
    elif model_name.startswith('claude'):
        return 'Anthropic'
    elif model_name.startswith('gemini'):
        return 'Google'
    return 'Unknown'


def clear_conversation():
    """Efface l'historique de conversation."""
    st.session_state.messages = []
    st.session_state.generation_count = 0


def add_message(role: str, content: str):
    """Ajoute un message à l'historique."""
    st.session_state.messages.append({
        "role": role,
        "content": content,
        "timestamp": datetime.now().strftime("%H:%M:%S")
    })


def get_api_key(model_name: str) -> Optional[str]:
    """Récupère la clé API pour un modèle."""
    provider = get_model_provider_name(model_name)
    
    # D'abord vérifier dans session state
    if provider in st.session_state.api_keys:
        return st.session_state.api_keys[provider]
    
    # Sinon essayer les variables d'environnement
    env_map = {
        'OpenAI': 'OPENAI_API_KEY',
        'Anthropic': 'ANTHROPIC_API_KEY',
        'Google': 'GOOGLE_API_KEY'
    }
    
    if provider in env_map:
        return os.getenv(env_map[provider])
    
    return None


# =============================================================================
# Interface Sidebar
# =============================================================================

with st.sidebar:
    st.title("⚙️ Configuration")
    
    # Sélection du modèle
    st.subheader("🤖 Modèle")
    available_models = manager.get_available_models()
    
    # Grouper les modèles par provider
    model_groups = {
        'OpenAI': [m for m in available_models if m.startswith(('gpt', 'o1', 'o3'))],
        'Anthropic': [m for m in available_models if m.startswith('claude')],
        'Google': [m for m in available_models if m.startswith('gemini')]
    }
    
    # Sélection avec groupes
    selected_model = st.selectbox(
        "Choisissez un modèle",
        options=available_models,
        format_func=lambda x: f"{x} ({get_model_provider_name(x)})",
        index=available_models.index(st.session_state.last_model) if st.session_state.last_model in available_models else 0
    )
    
    st.session_state.last_model = selected_model
    
    # Clés API
    st.subheader("🔑 Clés API")
    
    provider = get_model_provider_name(selected_model)
    api_key = st.text_input(
        f"Clé API {provider}",
        value=get_api_key(selected_model) or "",
        type="password",
        help=f"Entrez votre clé API {provider} ou définissez-la dans .env"
    )
    
    if api_key:
        st.session_state.api_keys[provider] = api_key
    
    # Paramètres de génération
    st.subheader("🎛️ Paramètres")
    
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=manager.get_default_param('temperature') or 0.7,
        step=0.1,
        help="Contrôle la créativité (0=déterministe, 2=très créatif)"
    )
    
    max_tokens = st.slider(
        "Max Tokens",
        min_value=50,
        max_value=4000,
        value=manager.get_default_param('max_tokens') or 1000,
        step=50,
        help="Longueur maximale de la réponse"
    )
    
    # Paramètres avancés
    with st.expander("Paramètres avancés"):
        top_p = st.slider(
            "Top P",
            min_value=0.0,
            max_value=1.0,
            value=manager.get_default_param('top_p') or 0.95,
            step=0.05,
            help="Nucleus sampling"
        )
        
        frequency_penalty = st.slider(
            "Frequency Penalty",
            min_value=0.0,
            max_value=2.0,
            value=manager.get_default_param('frequency_penalty') or 0.0,
            step=0.1,
            help="Pénalité pour la répétition de tokens"
        )
        
        presence_penalty = st.slider(
            "Presence Penalty",
            min_value=0.0,
            max_value=2.0,
            value=manager.get_default_param('presence_penalty') or 0.0,
            step=0.1,
            help="Pénalité pour l'utilisation de nouveaux topics"
        )
    
    # Mode de conversation
    st.subheader("💬 Mode")
    conversation_mode = st.checkbox(
        "Mode Conversation",
        value=st.session_state.conversation_mode,
        help="Active le mode conversation pour garder le contexte"
    )
    st.session_state.conversation_mode = conversation_mode
    
    if conversation_mode and st.button("🗑️ Effacer la conversation"):
        clear_conversation()
        st.rerun()
    
    # Statistiques
    st.subheader("📊 Statistiques")
    st.metric("Générations", st.session_state.generation_count)
    if st.session_state.messages:
        st.metric("Messages", len(st.session_state.messages))


# =============================================================================
# Interface principale
# =============================================================================

# En-tête
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.title("🤖 IA Multi-Modèles")
    st.caption("Interface unifiée pour OpenAI, Anthropic et Google")

# Tabs pour différentes fonctionnalités
tab1, tab2, tab3, tab4 = st.tabs(["💬 Chat", "🔄 Comparaison", "📝 Templates", "ℹ️ Info"])

# =============================================================================
# Tab 1: Chat principal
# =============================================================================

with tab1:
    # Afficher l'historique en mode conversation
    if st.session_state.conversation_mode and st.session_state.messages:
        st.subheader("Historique de conversation")
        for msg in st.session_state.messages:
            if msg['role'] == 'user':
                with st.chat_message("user"):
                    st.write(msg['content'])
                    st.caption(msg['timestamp'])
            else:
                with st.chat_message("assistant"):
                    st.write(msg['content'])
                    st.caption(msg['timestamp'])
        st.divider()
    
    # Zone de saisie
    prompt = st.text_area(
        "Votre question ou instruction:",
        height=100,
        placeholder="Exemple: Explique-moi la différence entre une liste et un tuple en Python"
    )
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        generate_button = st.button("🚀 Générer", type="primary", use_container_width=True)
    
    with col2:
        if st.session_state.conversation_mode:
            clear_button = st.button("🔄 Nouveau chat", use_container_width=True)
            if clear_button:
                clear_conversation()
                st.rerun()
    
    # Génération de la réponse
    if generate_button and prompt:
        if not api_key:
            st.error(f"⚠️ Veuillez entrer une clé API {provider}")
        else:
            try:
                with st.spinner(f"Génération avec {selected_model}..."):
                    # Obtenir le provider
                    provider_instance = manager.get_provider(selected_model, api_key)
                    
                    # Préparer les paramètres
                    params = {
                        'temperature': temperature,
                        'max_tokens': max_tokens,
                        'top_p': top_p,
                        'frequency_penalty': frequency_penalty,
                        'presence_penalty': presence_penalty
                    }
                    
                    # Générer la réponse
                    if st.session_state.conversation_mode and st.session_state.messages:
                        # Mode conversation
                        add_message("user", prompt)
                        messages_for_api = [
                            {"role": msg["role"], "content": msg["content"]}
                            for msg in st.session_state.messages
                        ]
                        response = provider_instance.chatter(messages_for_api, **params)
                        add_message("assistant", response)
                    else:
                        # Mode simple
                        response = provider_instance.generer_reponse(prompt, **params)
                    
                    # Incrémenter le compteur
                    st.session_state.generation_count += 1
                    
                    # Afficher la réponse
                    st.success("✅ Réponse générée avec succès!")
                    
                    with st.container():
                        st.markdown("### 🤖 Réponse")
                        st.write(response)
                        
                        # Métadonnées
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.caption(f"Modèle: {selected_model}")
                        with col2:
                            st.caption(f"Temperature: {temperature}")
                        with col3:
                            st.caption(f"Tokens max: {max_tokens}")
                    
                    # Option de copie
                    st.code(response, language=None)
                    
            except APIError as e:
                st.error(f"❌ Erreur API: {e}")
                
                # Proposer un fallback
                st.warning("💡 Voulez-vous essayer avec un autre modèle?")
                
                fallback_models = [m for m in available_models if m != selected_model][:3]
                
                col1, col2, col3 = st.columns(3)
                for i, model in enumerate(fallback_models):
                    with [col1, col2, col3][i]:
                        if st.button(f"Essayer {model}", key=f"fallback_{model}"):
                            st.session_state.last_model = model
                            st.rerun()
                            
            except Exception as e:
                st.error(f"❌ Erreur inattendue: {e}")


# =============================================================================
# Tab 2: Comparaison de modèles
# =============================================================================

with tab2:
    st.subheader("🔄 Comparaison de modèles")
    st.write("Comparez les réponses de différents modèles pour le même prompt.")
    
    comparison_prompt = st.text_area(
        "Prompt à comparer:",
        height=100,
        placeholder="Entrez un prompt pour comparer les réponses",
        key="comparison_prompt"
    )
    
    # Sélection des modèles à comparer
    models_to_compare = st.multiselect(
        "Modèles à comparer:",
        options=available_models,
        default=["gpt-4", "claude-3-opus", "gemini-pro"][:min(3, len(available_models))],
        max_selections=5
    )
    
    if st.button("🔄 Comparer", type="primary") and comparison_prompt and models_to_compare:
        results = {}
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, model in enumerate(models_to_compare):
            status_text.text(f"Génération avec {model}...")
            progress_bar.progress((i + 1) / len(models_to_compare))
            
            model_api_key = get_api_key(model)
            
            if not model_api_key:
                results[model] = f"⚠️ Clé API manquante pour {get_model_provider_name(model)}"
                continue
            
            try:
                provider = manager.get_provider(model, model_api_key)
                response = provider.generer_reponse(
                    comparison_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                results[model] = response
                
            except Exception as e:
                results[model] = f"❌ Erreur: {str(e)}"
        
        progress_bar.empty()
        status_text.empty()
        
        # Afficher les résultats
        st.markdown("### 📊 Résultats de la comparaison")
        
        for model, response in results.items():
            with st.expander(f"{model} ({get_model_provider_name(model)})", expanded=True):
                if response.startswith("❌") or response.startswith("⚠️"):
                    st.error(response)
                else:
                    st.write(response)


# =============================================================================
# Tab 3: Templates prédéfinis
# =============================================================================

with tab3:
    st.subheader("📝 Templates prédéfinis")
    st.write("Utilisez des templates prédéfinis pour des tâches courantes.")
    
    templates = {
        "Résumé": {
            "prompt": "Résume le texte suivant en 3 points clés:\n\n{text}",
            "description": "Créer un résumé concis d'un texte",
            "temperature": 0.3,
            "max_tokens": 200
        },
        "Traduction": {
            "prompt": "Traduis le texte suivant en {language}:\n\n{text}",
            "description": "Traduire un texte dans une autre langue",
            "temperature": 0.3,
            "max_tokens": 500
        },
        "Génération d'idées": {
            "prompt": "Génère 5 idées créatives pour {topic}:",
            "description": "Brainstorming et génération d'idées",
            "temperature": 0.9,
            "max_tokens": 300
        },
        "Code": {
            "prompt": "Écris une fonction Python qui {task}. Inclus des commentaires et un exemple d'utilisation.",
            "description": "Génération de code avec documentation",
            "temperature": 0.3,
            "max_tokens": 500
        },
        "Email professionnel": {
            "prompt": "Rédige un email professionnel pour {purpose}. Contexte: {context}",
            "description": "Rédaction d'emails professionnels",
            "temperature": 0.5,
            "max_tokens": 300
        },
        "Analyse": {
            "prompt": "Analyse les avantages et inconvénients de {subject}:",
            "description": "Analyse structurée d'un sujet",
            "temperature": 0.5,
            "max_tokens": 400
        }
    }
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        selected_template = st.selectbox(
            "Choisir un template:",
            options=list(templates.keys())
        )
        
        template_info = templates[selected_template]
        st.info(template_info["description"])
        
        st.caption(f"Temperature suggérée: {template_info['temperature']}")
        st.caption(f"Tokens suggérés: {template_info['max_tokens']}")
    
    with col2:
        st.markdown("### Personnalisation du template")
        
        # Extraire les variables du template
        import re
        variables = re.findall(r'\{(\w+)\}', template_info["prompt"])
        
        values = {}
        for var in variables:
            if var == "text":
                values[var] = st.text_area(
                    f"Entrez le {var}:",
                    height=150,
                    key=f"template_{var}"
                )
            else:
                values[var] = st.text_input(
                    f"Entrez: {var}",
                    key=f"template_{var}"
                )
        
        if st.button("🚀 Générer avec le template", type="primary"):
            if all(values.values()):
                # Remplir le template
                filled_prompt = template_info["prompt"].format(**values)
                
                if not api_key:
                    st.error(f"⚠️ Veuillez entrer une clé API")
                else:
                    try:
                        with st.spinner("Génération en cours..."):
                            provider = manager.get_provider(selected_model, api_key)
                            response = provider.generer_reponse(
                                filled_prompt,
                                temperature=template_info["temperature"],
                                max_tokens=template_info["max_tokens"]
                            )
                            
                            st.success("✅ Généré avec succès!")
                            st.markdown("### Résultat")
                            st.write(response)
                            
                    except Exception as e:
                        st.error(f"❌ Erreur: {e}")
            else:
                st.warning("⚠️ Veuillez remplir tous les champs")


# =============================================================================
# Tab 4: Informations
# =============================================================================

with tab4:
    st.subheader("ℹ️ Informations sur le module")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📊 Modèles disponibles")
        
        providers_info = manager.get_providers_info()
        
        for provider_name, models in providers_info.items():
            with st.expander(f"{provider_name} ({len(models)} modèles)"):
                for model in models[:10]:  # Limiter l'affichage
                    st.write(f"• {model}")
                if len(models) > 10:
                    st.caption(f"... et {len(models) - 10} autres")
    
    with col2:
        st.markdown("### 🔧 Configuration actuelle")
        
        config_info = {
            "Temperature par défaut": manager.get_default_param('temperature'),
            "Max tokens par défaut": manager.get_default_param('max_tokens'),
            "Top P par défaut": manager.get_default_param('top_p'),
            "Top K par défaut": manager.get_default_param('top_k'),
        }
        
        for key, value in config_info.items():
            st.metric(key, value)
    
    st.divider()
    
    st.markdown("### 📚 Guide d'utilisation")
    
    with st.expander("🔑 Configuration des clés API"):
        st.markdown("""
        1. **Option 1: Interface** - Entrez votre clé dans la barre latérale
        2. **Option 2: Fichier .env** - Créez un fichier `.env` avec:
           ```
           OPENAI_API_KEY=sk-...
           ANTHROPIC_API_KEY=sk-ant-...
           GOOGLE_API_KEY=...
           ```
        3. **Option 3: Variables d'environnement** - Définissez les variables dans votre système
        """)
    
    with st.expander("🎛️ Paramètres de génération"):
        st.markdown("""
        - **Temperature** (0-2): Contrôle la créativité. 0 = déterministe, 2 = très créatif
        - **Max Tokens**: Nombre maximum de tokens dans la réponse
        - **Top P** (0-1): Nucleus sampling, alternative à temperature
        - **Frequency Penalty** (0-2): Réduit la répétition de mots
        - **Presence Penalty** (0-2): Encourage de nouveaux sujets
        """)
    
    with st.expander("💡 Conseils d'utilisation"):
        st.markdown("""
        - Pour des réponses factuelles: Temperature basse (0.3-0.5)
        - Pour de la créativité: Temperature haute (0.8-1.2)
        - Pour du code: Temperature très basse (0.1-0.3)
        - Pour des conversations: Mode conversation activé
        - Pour comparer: Utilisez l'onglet Comparaison
        """)
    
    st.divider()
    
    # Footer
    st.caption("Module IA Provider Unifié - Interface Streamlit")
    st.caption(f"Version 1.0 | {datetime.now().strftime('%Y')}")