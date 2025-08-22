"""
Module IA Provider Unifié
========================
Interface unifiée pour interagir avec différents modèles de langage (LLM)
via leurs API respectives (OpenAI, Anthropic, Google Gemini).

NOTES DE COMPATIBILITÉ IMPORTANTES:
- GPT-4.1 famille : utilise max_completion_tokens (pas max_tokens)
- GPT-5 famille : utilise reasoning_effort et verbosity
- Claude 4 : supporte le mode thinking avec budget_tokens
- Claude Opus 4.1 : ne permet pas temperature + top_p ensemble
- Gemini : utilise max_output_tokens

Le module gère automatiquement ces différences.
"""

import os
import yaml
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List, Type
from dotenv import load_dotenv

# Import des bibliothèques des providers (à installer via pip)
try:
    import openai
except ImportError:
    openai = None
    print("Attention: bibliothèque openai non installée")

try:
    import anthropic
except ImportError:
    anthropic = None
    print("Attention: bibliothèque anthropic non installée")

try:
    import google.generativeai as genai
except ImportError:
    genai = None
    print("Attention: bibliothèque google-generativeai non installée")


# =============================================================================
# Exceptions personnalisées
# =============================================================================

class APIError(Exception):
    """Exception levée lors d'erreurs d'API."""
    pass


class UnknownModelError(ValueError):
    """Exception levée pour un modèle non reconnu."""
    pass


# =============================================================================
# Fonctions utilitaires
# =============================================================================

def load_config() -> Dict[str, Any]:
    """
    Charge la configuration depuis config.yaml ou retourne les défauts.
    
    Returns:
        dict: Configuration avec paramètres par défaut
    """
    config_path = "config.yaml"
    default_config = {
        'temperature': 0.7,
        'max_tokens': 1000,
        'top_p': 0.95,
        'top_k': 40,
        'frequency_penalty': 0,
        'presence_penalty': 0,
        'seed': None
    }
    
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                user_config = yaml.safe_load(f) or {}
                default_config.update(user_config)
        except Exception as e:
            print(f"Erreur lors de la lecture de la configuration: {e}")
    
    return default_config


def load_api_key(provider_name: str) -> str:
    """
    Récupère la clé API pour un provider donné depuis l'environnement.
    
    Args:
        provider_name: Nom de la classe du provider
        
    Returns:
        str: Clé API
        
    Raises:
        ValueError: Si la clé n'est pas trouvée
    """
    load_dotenv()
    
    env_mapping = {
        'OpenAIProvider': 'OPENAI_API_KEY',
        'AnthropicProvider': 'ANTHROPIC_API_KEY',
        'GoogleProvider': 'GOOGLE_API_KEY'
    }
    
    env_var = env_mapping.get(provider_name)
    
    if env_var:
        api_key = os.getenv(env_var)
        if api_key:
            return api_key
    
    raise ValueError(
        f"Clé API non trouvée pour {provider_name}. "
        f"Veuillez définir {env_var} dans .env ou la fournir explicitement."
    )


# =============================================================================
# Classe de base abstraite
# =============================================================================

class BaseProvider(ABC):
    """
    Classe de base abstraite pour tous les providers IA.
    Définit l'interface commune que tous les providers doivent implémenter.
    """
    
    def __init__(self, model_name: str, api_key: str):
        """
        Initialise le provider avec le modèle et la clé API.
        
        Args:
            model_name: Nom du modèle à utiliser
            api_key: Clé API pour l'authentification
        """
        if not api_key:
            raise ValueError("La clé API ne peut pas être vide")
        
        self.model_name = model_name
        self.api_key = api_key
        self.default_params = load_config()
    
    @abstractmethod
    def generer_reponse(self, prompt: str, **kwargs) -> str:
        """
        Génère une réponse à partir d'un prompt simple.
        
        Args:
            prompt: Le texte d'entrée
            **kwargs: Paramètres additionnels (temperature, max_tokens, etc.)
            
        Returns:
            str: La réponse générée
        """
        pass
    
    @abstractmethod
    def chatter(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        Gère une conversation multi-tours.
        
        Args:
            messages: Liste de messages avec 'role' et 'content'
            **kwargs: Paramètres additionnels
            
        Returns:
            str: La réponse de l'assistant
        """
        pass
    
    def _preparer_parametres(self, **kwargs) -> Dict[str, Any]:
        """
        Fusionne les paramètres par défaut avec ceux fournis.
        
        Args:
            **kwargs: Paramètres fournis par l'utilisateur
            
        Returns:
            dict: Paramètres fusionnés
        """
        params = self.default_params.copy()
        
        # Filtrer les valeurs None
        kwargs_filtered = {k: v for k, v in kwargs.items() if v is not None}
        params.update(kwargs_filtered)
        
        # Retirer les paramètres None du résultat final
        return {k: v for k, v in params.items() if v is not None}


# =============================================================================
# Provider OpenAI (GPT-4 et antérieurs)
# =============================================================================

class OpenAIProvider(BaseProvider):
    """Provider pour les modèles OpenAI classiques (GPT-4, GPT-3.5, etc.)"""
    
    def __init__(self, model_name: str, api_key: str):
        """
        Initialise le client OpenAI.
        
        Args:
            model_name: Nom du modèle OpenAI
            api_key: Clé API OpenAI
        """
        super().__init__(model_name, api_key)
        
        if openai is None:
            raise ImportError("Installez openai: pip install openai")
        
        self.client = openai.OpenAI(api_key=api_key)
    
    def generer_reponse(self, prompt: str, **kwargs) -> str:
        """
        Génère une réponse avec l'API OpenAI.
        
        Args:
            prompt: Le prompt utilisateur
            **kwargs: Paramètres OpenAI (temperature, max_tokens, etc.)
            
        Returns:
            str: La réponse générée
        """
        if not prompt:
            raise ValueError("Le prompt ne peut pas être vide")
        
        params = self._preparer_parametres(**kwargs)
        
        # Mapper les noms de paramètres si nécessaire
        if 'max_tokens' in params:
            # Certains modèles récents utilisent max_completion_tokens
            if self.model_name in ['gpt-4.1', 'gpt-4.1-mini', 'gpt-5']:
                params['max_completion_tokens'] = params.pop('max_tokens')
        
        messages = [{"role": "user", "content": prompt}]
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                **params
            )
            return response.choices[0].message.content
        except Exception as e:
            raise APIError(f"Erreur OpenAI: {str(e)}")
    
    def chatter(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        Gère une conversation avec l'API OpenAI.
        
        Args:
            messages: Historique de la conversation
            **kwargs: Paramètres OpenAI
            
        Returns:
            str: La réponse de l'assistant
        """
        if not messages:
            raise ValueError("La liste de messages ne peut pas être vide")
        
        # Valider le format des messages
        for msg in messages:
            if 'role' not in msg or 'content' not in msg:
                raise ValueError("Chaque message doit avoir 'role' et 'content'")
        
        params = self._preparer_parametres(**kwargs)
        
        # Mapper les noms de paramètres si nécessaire
        if 'max_tokens' in params:
            if self.model_name in ['gpt-4.1', 'gpt-4.1-mini', 'gpt-5']:
                params['max_completion_tokens'] = params.pop('max_tokens')
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                **params
            )
            return response.choices[0].message.content
        except Exception as e:
            raise APIError(f"Erreur OpenAI: {str(e)}")


# =============================================================================
# Provider GPT-5 (OpenAI nouvelle génération)
# =============================================================================

class GPT5Provider(BaseProvider):
    """
    Provider spécifique pour GPT-5 avec ses paramètres uniques.
    GPT-5 introduit reasoning_effort et verbosity.
    """
    
    def __init__(self, model_name: str, api_key: str):
        """
        Initialise le client pour GPT-5.
        
        Args:
            model_name: Nom du modèle GPT-5 (gpt-5, gpt-5-mini, gpt-5-nano)
            api_key: Clé API OpenAI
        """
        super().__init__(model_name, api_key)
        
        if openai is None:
            raise ImportError("Installez openai: pip install openai")
        
        self.client = openai.OpenAI(api_key=api_key)
        
        # Paramètres par défaut spécifiques à GPT-5
        self.gpt5_defaults = {
            'reasoning_effort': 'medium',  # minimal, low, medium, high
            'verbosity': 'medium'  # low, medium, high
        }
    
    def _preparer_parametres_gpt5(self, **kwargs) -> Dict[str, Any]:
        """
        Prépare les paramètres spécifiques à GPT-5.
        
        Args:
            **kwargs: Paramètres utilisateur
            
        Returns:
            dict: Paramètres formatés pour GPT-5
        """
        # Commencer avec les paramètres de base
        params = self._preparer_parametres(**kwargs)
        
        # Ajouter les paramètres spécifiques à GPT-5
        params['reasoning_effort'] = kwargs.get('reasoning_effort', self.gpt5_defaults['reasoning_effort'])
        params['verbosity'] = kwargs.get('verbosity', self.gpt5_defaults['verbosity'])
        
        # GPT-5 n'utilise pas temperature/top_p de la même manière
        # avec reasoning_effort, donc on peut les retirer si non explicites
        if 'reasoning_effort' in params and params['reasoning_effort'] != 'minimal':
            # En mode raisonnement, certains paramètres sont ignorés
            params.pop('temperature', None)
            params.pop('top_p', None)
        
        # Gérer max_tokens différemment pour GPT-5
        if 'max_tokens' in params:
            # GPT-5 utilise toujours max_tokens, pas max_completion_tokens
            pass
        
        return params
    
    def generer_reponse(self, prompt: str, **kwargs) -> str:
        """
        Génère une réponse avec GPT-5.
        
        Args:
            prompt: Le prompt utilisateur
            **kwargs: Paramètres incluant reasoning_effort et verbosity
            
        Returns:
            str: La réponse générée
        """
        if not prompt:
            raise ValueError("Le prompt ne peut pas être vide")
        
        params = self._preparer_parametres_gpt5(**kwargs)
        
        messages = [{"role": "user", "content": prompt}]
        
        try:
            # Utiliser l'API standard mais avec les paramètres GPT-5
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                **params
            )
            return response.choices[0].message.content
            
        except Exception as e:
            # Vérifier si c'est une erreur de paramètre non supporté
            if "reasoning_effort" in str(e):
                # Fallback sans les paramètres GPT-5 si erreur
                params_fallback = {k: v for k, v in params.items() 
                                 if k not in ['reasoning_effort', 'verbosity']}
                try:
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        **params_fallback
                    )
                    return response.choices[0].message.content
                except Exception as e2:
                    raise APIError(f"Erreur GPT-5 (fallback): {str(e2)}")
            
            raise APIError(f"Erreur GPT-5: {str(e)}")
    
    def chatter(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        Gère une conversation avec GPT-5.
        
        Args:
            messages: Historique de la conversation
            **kwargs: Paramètres incluant reasoning_effort et verbosity
            
        Returns:
            str: La réponse de l'assistant
        """
        if not messages:
            raise ValueError("La liste de messages ne peut pas être vide")
        
        # Valider le format des messages
        for msg in messages:
            if 'role' not in msg or 'content' not in msg:
                raise ValueError("Chaque message doit avoir 'role' et 'content'")
        
        params = self._preparer_parametres_gpt5(**kwargs)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                **params
            )
            return response.choices[0].message.content
            
        except Exception as e:
            # Fallback sans paramètres GPT-5 si nécessaire
            if "reasoning_effort" in str(e) or "verbosity" in str(e):
                params_fallback = {k: v for k, v in params.items() 
                                 if k not in ['reasoning_effort', 'verbosity']}
                try:
                    response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        **params_fallback
                    )
                    return response.choices[0].message.content
                except Exception as e2:
                    raise APIError(f"Erreur GPT-5 (fallback): {str(e2)}")
            
            raise APIError(f"Erreur GPT-5: {str(e)}")


# =============================================================================
# Provider Anthropic
# =============================================================================

class AnthropicProvider(BaseProvider):
    """Provider pour les modèles Anthropic Claude"""
    
    def __init__(self, model_name: str, api_key: str):
        """
        Initialise le client Anthropic.
        
        Args:
            model_name: Nom du modèle Claude
            api_key: Clé API Anthropic
        """
        super().__init__(model_name, api_key)
        
        if anthropic is None:
            raise ImportError("Installez anthropic: pip install anthropic")
        
        self.client = anthropic.Anthropic(api_key=api_key)
    
    def _preparer_parametres_anthropic(self, **kwargs) -> Dict[str, Any]:
        """
        Prépare les paramètres spécifiques à Anthropic.
        
        Args:
            **kwargs: Paramètres utilisateur
            
        Returns:
            dict: Paramètres formatés pour Anthropic
        """
        params = self._preparer_parametres(**kwargs)
        
        # Anthropic requiert max_tokens
        if 'max_tokens' not in params:
            params['max_tokens'] = 1000
        
        # Gestion de stop_sequences vs stop
        if 'stop' in params:
            params['stop_sequences'] = params.pop('stop')
        
        # Pour Claude 4, gérer le paramètre thinking
        if self.model_name.startswith('claude-sonnet-4') or self.model_name.startswith('claude-opus-4'):
            if 'thinking_budget' in kwargs:
                params['thinking'] = {
                    'type': 'enabled',
                    'budget_tokens': kwargs['thinking_budget']
                }
            elif 'thinking' in kwargs:
                params['thinking'] = kwargs['thinking']
        
        # Pour Opus 4.1, ne pas utiliser temperature et top_p ensemble
        if 'claude-opus-4-1' in self.model_name or 'claude-opus-4.1' in self.model_name:
            if 'temperature' in params and 'top_p' in params:
                # Garder seulement temperature par défaut
                params.pop('top_p')
        
        return params
    
    def generer_reponse(self, prompt: str, **kwargs) -> str:
        """
        Génère une réponse avec l'API Anthropic.
        
        Args:
            prompt: Le prompt utilisateur
            **kwargs: Paramètres Anthropic
            
        Returns:
            str: La réponse générée
        """
        if not prompt:
            raise ValueError("Le prompt ne peut pas être vide")
        
        params = self._preparer_parametres_anthropic(**kwargs)
        
        messages = [{"role": "user", "content": prompt}]
        
        try:
            response = self.client.messages.create(
                model=self.model_name,
                messages=messages,
                **params
            )
            return response.content[0].text
        except Exception as e:
            raise APIError(f"Erreur Anthropic: {str(e)}")
    
    def chatter(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        Gère une conversation avec l'API Anthropic.
        
        Args:
            messages: Historique de la conversation
            **kwargs: Paramètres Anthropic
            
        Returns:
            str: La réponse de l'assistant
        """
        if not messages:
            raise ValueError("La liste de messages ne peut pas être vide")
        
        # Valider le format des messages
        for msg in messages:
            if 'role' not in msg or 'content' not in msg:
                raise ValueError("Chaque message doit avoir 'role' et 'content'")
            if msg['role'] not in ['user', 'assistant']:
                raise ValueError("Les rôles doivent être 'user' ou 'assistant'")
        
        params = self._preparer_parametres_anthropic(**kwargs)
        
        try:
            response = self.client.messages.create(
                model=self.model_name,
                messages=messages,
                **params
            )
            return response.content[0].text
        except Exception as e:
            raise APIError(f"Erreur Anthropic: {str(e)}")


# =============================================================================
# Provider Google
# =============================================================================

class GoogleProvider(BaseProvider):
    """Provider pour les modèles Google Gemini"""
    
    def __init__(self, model_name: str, api_key: str):
        """
        Initialise le client Google Gemini.
        
        Args:
            model_name: Nom du modèle Gemini
            api_key: Clé API Google
        """
        super().__init__(model_name, api_key)
        
        if genai is None:
            raise ImportError("Installez google-generativeai: pip install google-generativeai")
        
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
    
    def generer_reponse(self, prompt: str, **kwargs) -> str:
        """
        Génère une réponse avec l'API Google Gemini.
        
        Args:
            prompt: Le prompt utilisateur
            **kwargs: Paramètres Gemini
            
        Returns:
            str: La réponse générée
        """
        if not prompt:
            raise ValueError("Le prompt ne peut pas être vide")
        
        params = self._preparer_parametres(**kwargs)
        
        # Mapper les paramètres vers les noms Google
        generation_config = {}
        
        if 'temperature' in params:
            generation_config['temperature'] = params['temperature']
        if 'max_tokens' in params:
            generation_config['max_output_tokens'] = params['max_tokens']
        if 'top_p' in params:
            generation_config['top_p'] = params['top_p']
        if 'top_k' in params:
            generation_config['top_k'] = params['top_k']
        if 'stop_sequences' in params:
            generation_config['stop_sequences'] = params['stop_sequences']
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=generation_config
            )
            return response.text
        except Exception as e:
            raise APIError(f"Erreur Google: {str(e)}")
    
    def chatter(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        Gère une conversation avec l'API Google Gemini.
        
        Args:
            messages: Historique de la conversation
            **kwargs: Paramètres Gemini
            
        Returns:
            str: La réponse de l'assistant
        """
        if not messages:
            raise ValueError("La liste de messages ne peut pas être vide")
        
        params = self._preparer_parametres(**kwargs)
        
        # Mapper les paramètres
        generation_config = {}
        
        if 'temperature' in params:
            generation_config['temperature'] = params['temperature']
        if 'max_tokens' in params:
            generation_config['max_output_tokens'] = params['max_tokens']
        if 'top_p' in params:
            generation_config['top_p'] = params['top_p']
        if 'top_k' in params:
            generation_config['top_k'] = params['top_k']
        
        # Convertir les messages au format Gemini
        chat = self.model.start_chat(history=[])
        
        try:
            # Envoyer tous les messages sauf le dernier comme historique
            for msg in messages[:-1]:
                if msg['role'] == 'user':
                    chat.send_message(msg['content'])
            
            # Envoyer le dernier message et obtenir la réponse
            if messages[-1]['role'] == 'user':
                response = chat.send_message(
                    messages[-1]['content'],
                    generation_config=generation_config
                )
                return response.text
            else:
                raise ValueError("Le dernier message doit être de l'utilisateur")
                
        except Exception as e:
            raise APIError(f"Erreur Google: {str(e)}")


# =============================================================================
# Gestionnaire central des providers
# =============================================================================

class ProviderManager:
    """
    Gestionnaire central pour tous les providers IA.
    Permet la sélection dynamique et l'enregistrement de nouveaux providers.
    """
    
    def __init__(self):
        """Initialise le gestionnaire avec les providers par défaut."""
        self.providers: Dict[Type[BaseProvider], List[str]] = {}
        self.model_to_provider: Dict[str, Type[BaseProvider]] = {}
        self.config = load_config()
        
        # Enregistrer les providers par défaut
        self._register_default_providers()
    
    def _register_default_providers(self):
        """Enregistre les providers intégrés avec leurs modèles."""
        
        # OpenAI models classiques (GPT-4 et antérieurs)
        self.register_provider(OpenAIProvider, [
            "gpt-4",
            "gpt-4-turbo",
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4.1",
            "gpt-4.1-mini",
            "gpt-4.1-nano",
            "gpt-3.5-turbo",
            "o1",
            "o1-mini",
            "o3",
            "o3-mini"
        ])
        
        # GPT-5 (nouvelle génération avec paramètres spécifiques)
        self.register_provider(GPT5Provider, [
            "gpt-5",
            "gpt-5-mini",
            "gpt-5-nano",
            "gpt-5-chat-latest"
        ])
        
        # Anthropic Claude models
        self.register_provider(AnthropicProvider, [
            "claude-3-opus-20240229",
            "claude-3-sonnet-20240229",
            "claude-3-haiku-20240307",
            "claude-3.5-sonnet-20240620",
            "claude-3.5-sonnet-20241022",
            "claude-3.5-haiku-20241022",
            "claude-3.7-sonnet",
            "claude-sonnet-4-20250514",
            "claude-opus-4",
            "claude-opus-4-1-20250805",
            # Aliases simplifiés
            "claude-3-opus",
            "claude-3-sonnet",
            "claude-3-haiku",
            "claude-3.5-sonnet",
            "claude-3.5-haiku",
            "claude-4-sonnet",
            "claude-4-opus",
            "claude-4.1-opus"
        ])
        
        # Google Gemini models
        self.register_provider(GoogleProvider, [
            "gemini-pro",
            "gemini-1.5-pro",
            "gemini-1.5-pro-latest",
            "gemini-1.5-flash",
            "gemini-1.5-flash-8b",
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash-preview",
            "gemini-ultra"
        ])
    
    def register_provider(self, provider_class: Type[BaseProvider], models: List[str]):
        """
        Enregistre un nouveau provider avec ses modèles.
        
        Args:
            provider_class: Classe du provider (doit hériter de BaseProvider)
            models: Liste des noms de modèles supportés
            
        Raises:
            TypeError: Si la classe n'hérite pas de BaseProvider
            ValueError: Si aucun modèle n'est fourni
        """
        if not issubclass(provider_class, BaseProvider):
            raise TypeError(f"{provider_class.__name__} doit hériter de BaseProvider")
        
        if not models:
            raise ValueError("Au moins un modèle doit être spécifié")
        
        self.providers[provider_class] = models
        
        # Créer le mapping modèle -> provider
        for model in models:
            if model in self.model_to_provider:
                print(f"Attention: {model} est déjà enregistré, écrasement du provider")
            self.model_to_provider[model] = provider_class
        
        print(f"Provider {provider_class.__name__} enregistré avec {len(models)} modèles")
    
    def get_provider(self, model_name: str, api_key: Optional[str] = None) -> BaseProvider:
        """
        Retourne une instance du provider approprié pour le modèle.
        
        Args:
            model_name: Nom du modèle à utiliser
            api_key: Clé API (optionnel, sera chargée depuis l'environnement si absente)
            
        Returns:
            BaseProvider: Instance du provider configuré
            
        Raises:
            UnknownModelError: Si le modèle n'est pas reconnu
            ValueError: Si la clé API ne peut pas être trouvée
        """
        if model_name not in self.model_to_provider:
            available = self.get_available_models()
            raise UnknownModelError(
                f"Modèle '{model_name}' non reconnu. "
                f"Modèles disponibles: {', '.join(available[:10])}..."
            )
        
        provider_class = self.model_to_provider[model_name]
        
        # Charger la clé API si non fournie
        if api_key is None:
            try:
                api_key = load_api_key(provider_class.__name__)
            except ValueError as e:
                raise ValueError(
                    f"Impossible de charger la clé API pour {provider_class.__name__}. "
                    f"Veuillez la fournir explicitement ou la définir dans .env: {e}"
                )
        
        return provider_class(model_name, api_key)
    
    def get_available_models(self) -> List[str]:
        """
        Retourne la liste de tous les modèles disponibles.
        
        Returns:
            List[str]: Liste des noms de modèles
        """
        return sorted(list(self.model_to_provider.keys()))
    
    def get_default_param(self, param_name: str) -> Any:
        """
        Récupère la valeur par défaut d'un paramètre.
        
        Args:
            param_name: Nom du paramètre
            
        Returns:
            Any: Valeur par défaut du paramètre
        """
        return self.config.get(param_name)
    
    def get_providers_info(self) -> Dict[str, List[str]]:
        """
        Retourne les informations sur tous les providers enregistrés.
        
        Returns:
            Dict[str, List[str]]: Mapping provider_name -> liste de modèles
        """
        return {
            provider_class.__name__: models
            for provider_class, models in self.providers.items()
        }


# =============================================================================
# Instance globale du gestionnaire (singleton pattern)
# =============================================================================

manager = ProviderManager()


# =============================================================================
# Exports pour faciliter l'import
# =============================================================================

__all__ = [
    'BaseProvider',
    'OpenAIProvider',
    'GPT5Provider',
    'AnthropicProvider',
    'GoogleProvider',
    'ProviderManager',
    'manager',
    'APIError',
    'UnknownModelError',
    'load_config',
    'load_api_key'
]