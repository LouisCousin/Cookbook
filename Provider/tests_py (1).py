"""
Tests unitaires pour le module IA Provider
==========================================
Tests complets avec pytest pour toutes les fonctions du module.
"""

import pytest
import os
import yaml
from unittest.mock import Mock, MagicMock, patch, mock_open
from typing import Dict, Any

# Import du module à tester
from stubs import (
    BaseProvider, OpenAIProvider, GPT5Provider, AnthropicProvider, GoogleProvider,
    ProviderManager, APIError, UnknownModelError,
    load_config, load_api_key, manager
)


# =============================================================================
# Fixtures communes
# =============================================================================

@pytest.fixture
def mock_config():
    """Configuration de test par défaut."""
    return {
        'temperature': 0.7,
        'max_tokens': 1000,
        'top_p': 0.95,
        'top_k': 40,
        'frequency_penalty': 0,
        'presence_penalty': 0
    }


@pytest.fixture
def mock_api_keys():
    """Clés API de test."""
    return {
        'OPENAI_API_KEY': 'test-openai-key',
        'ANTHROPIC_API_KEY': 'test-anthropic-key',
        'GOOGLE_API_KEY': 'test-google-key'
    }


@pytest.fixture
def sample_messages():
    """Messages de test pour les conversations."""
    return [
        {"role": "user", "content": "Bonjour"},
        {"role": "assistant", "content": "Bonjour! Comment puis-je vous aider?"},
        {"role": "user", "content": "Quelle est la capitale de la France?"}
    ]


# =============================================================================
# Tests des fonctions utilitaires
# =============================================================================

class TestLoadConfig:
    """Tests pour la fonction load_config."""
    
    def test_load_config_default(self):
        """Test du chargement de la configuration par défaut."""
        with patch('os.path.exists', return_value=False):
            config = load_config()
            assert config['temperature'] == 0.7
            assert config['max_tokens'] == 1000
            assert config['top_p'] == 0.95
            assert config['top_k'] == 40
    
    def test_load_config_from_file(self):
        """Test du chargement depuis un fichier YAML."""
        yaml_content = """
        temperature: 0.5
        max_tokens: 500
        custom_param: test
        """
        
        with patch('os.path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data=yaml_content)):
                config = load_config()
                assert config['temperature'] == 0.5
                assert config['max_tokens'] == 500
                assert config['custom_param'] == 'test'
                assert config['top_p'] == 0.95  # Valeur par défaut
    
    def test_load_config_invalid_yaml(self):
        """Test avec un fichier YAML invalide."""
        with patch('os.path.exists', return_value=True):
            with patch('builtins.open', side_effect=Exception("Erreur YAML")):
                config = load_config()
                # Doit retourner les valeurs par défaut
                assert config['temperature'] == 0.7


class TestLoadApiKey:
    """Tests pour la fonction load_api_key."""
    
    def test_load_api_key_openai(self, mock_api_keys):
        """Test du chargement de la clé OpenAI."""
        with patch.dict(os.environ, mock_api_keys):
            key = load_api_key('OpenAIProvider')
            assert key == 'test-openai-key'
    
    def test_load_api_key_anthropic(self, mock_api_keys):
        """Test du chargement de la clé Anthropic."""
        with patch.dict(os.environ, mock_api_keys):
            key = load_api_key('AnthropicProvider')
            assert key == 'test-anthropic-key'
    
    def test_load_api_key_google(self, mock_api_keys):
        """Test du chargement de la clé Google."""
        with patch.dict(os.environ, mock_api_keys):
            key = load_api_key('GoogleProvider')
            assert key == 'test-google-key'
    
    def test_load_api_key_missing(self):
        """Test avec une clé manquante."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="Clé API non trouvée"):
                load_api_key('OpenAIProvider')
    
    def test_load_api_key_unknown_provider(self):
        """Test avec un provider inconnu."""
        with pytest.raises(ValueError):
            load_api_key('UnknownProvider')


# =============================================================================
# Tests de la classe BaseProvider
# =============================================================================

class TestBaseProvider:
    """Tests pour la classe abstraite BaseProvider."""
    
    def test_cannot_instantiate_directly(self):
        """Test qu'on ne peut pas instancier BaseProvider directement."""
        with pytest.raises(TypeError):
            BaseProvider("model", "key")
    
    def test_init_with_empty_key(self):
        """Test l'initialisation avec une clé vide."""
        class TestProvider(BaseProvider):
            def generer_reponse(self, prompt, **kwargs):
                pass
            def chatter(self, messages, **kwargs):
                pass
        
        with pytest.raises(ValueError, match="La clé API ne peut pas être vide"):
            TestProvider("model", "")
    
    def test_preparer_parametres(self, mock_config):
        """Test de la fusion des paramètres."""
        class TestProvider(BaseProvider):
            def generer_reponse(self, prompt, **kwargs):
                pass
            def chatter(self, messages, **kwargs):
                pass
        
        with patch('stubs.load_config', return_value=mock_config):
            provider = TestProvider("model", "key")
            
            # Test avec paramètres par défaut
            params = provider._preparer_parametres()
            assert params['temperature'] == 0.7
            
            # Test avec surcharge
            params = provider._preparer_parametres(temperature=0.5, new_param='test')
            assert params['temperature'] == 0.5
            assert params['new_param'] == 'test'
            
            # Test avec None (doit être filtré)
            params = provider._preparer_parametres(temperature=None)
            assert 'temperature' not in params or params['temperature'] == 0.7


# =============================================================================
# Tests du provider OpenAI
# =============================================================================

class TestOpenAIProvider:
    """Tests pour OpenAIProvider."""
    
    @pytest.fixture
    def mock_openai(self):
        """Mock du module openai."""
        with patch('stubs.openai') as mock:
            mock.OpenAI = MagicMock()
            yield mock
    
    def test_init(self, mock_openai):
        """Test de l'initialisation."""
        provider = OpenAIProvider("gpt-4", "test-key")
        assert provider.model_name == "gpt-4"
        assert provider.api_key == "test-key"
        mock_openai.OpenAI.assert_called_once_with(api_key="test-key")
    
    def test_generer_reponse_success(self, mock_openai):
        """Test de génération de réponse réussie."""
        provider = OpenAIProvider("gpt-4", "test-key")
        
        # Mock de la réponse
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Réponse test"))]
        provider.client.chat.completions.create.return_value = mock_response
        
        response = provider.generer_reponse("Test prompt", temperature=0.5)
        
        assert response == "Réponse test"
        provider.client.chat.completions.create.assert_called_once()
        
        # Vérifier les arguments
        call_kwargs = provider.client.chat.completions.create.call_args[1]
        assert call_kwargs['model'] == "gpt-4"
        assert call_kwargs['messages'][0]['content'] == "Test prompt"
        assert 'temperature' in call_kwargs
    
    def test_generer_reponse_empty_prompt(self, mock_openai):
        """Test avec un prompt vide."""
        provider = OpenAIProvider("gpt-4", "test-key")
        
        with pytest.raises(ValueError, match="Le prompt ne peut pas être vide"):
            provider.generer_reponse("")
    
    def test_generer_reponse_api_error(self, mock_openai):
        """Test de gestion d'erreur API."""
        provider = OpenAIProvider("gpt-4", "test-key")
        provider.client.chat.completions.create.side_effect = Exception("API Error")
        
        with pytest.raises(APIError, match="Erreur OpenAI"):
            provider.generer_reponse("Test")
    
    def test_chatter_success(self, mock_openai, sample_messages):
        """Test de conversation réussie."""
        provider = OpenAIProvider("gpt-4", "test-key")
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Paris"))]
        provider.client.chat.completions.create.return_value = mock_response
        
        response = provider.chatter(sample_messages)
        
        assert response == "Paris"
        provider.client.chat.completions.create.assert_called_once()
        
        call_kwargs = provider.client.chat.completions.create.call_args[1]
        assert call_kwargs['messages'] == sample_messages
    
    def test_chatter_invalid_format(self, mock_openai):
        """Test avec des messages invalides."""
        provider = OpenAIProvider("gpt-4", "test-key")
        
        invalid_messages = [{"invalid": "format"}]
        with pytest.raises(ValueError, match="'role' et 'content'"):
            provider.chatter(invalid_messages)
    
    def test_max_completion_tokens_mapping(self, mock_openai):
        """Test du mapping max_tokens vers max_completion_tokens pour GPT-4.1."""
        provider = OpenAIProvider("gpt-4.1", "test-key")
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Test"))]
        provider.client.chat.completions.create.return_value = mock_response
        
        provider.generer_reponse("Test", max_tokens=500)
        
        call_kwargs = provider.client.chat.completions.create.call_args[1]
        assert 'max_completion_tokens' in call_kwargs
        assert call_kwargs['max_completion_tokens'] == 500
        assert 'max_tokens' not in call_kwargs
    
    def test_gpt41_mini_nano_mapping(self, mock_openai):
        """Test que gpt-4.1-mini et gpt-4.1-nano utilisent aussi max_completion_tokens."""
        for model in ["gpt-4.1-mini", "gpt-4.1-nano"]:
            provider = OpenAIProvider(model, "test-key")
            
            mock_response = MagicMock()
            mock_response.choices = [MagicMock(message=MagicMock(content="Test"))]
            provider.client.chat.completions.create.return_value = mock_response
            
            provider.generer_reponse("Test", max_tokens=300)
            
            call_kwargs = provider.client.chat.completions.create.call_args[1]
            assert 'max_completion_tokens' in call_kwargs
            assert call_kwargs['max_completion_tokens'] == 300


# =============================================================================
# Tests du provider GPT-5
# =============================================================================

class TestGPT5Provider:
    """Tests pour GPT5Provider avec ses paramètres spécifiques."""
    
    @pytest.fixture
    def mock_openai(self):
        """Mock du module openai."""
        with patch('stubs.openai') as mock:
            mock.OpenAI = MagicMock()
            yield mock
    
    def test_init(self, mock_openai):
        """Test de l'initialisation avec les défauts GPT-5."""
        provider = GPT5Provider("gpt-5", "test-key")
        assert provider.model_name == "gpt-5"
        assert provider.api_key == "test-key"
        assert provider.gpt5_defaults['reasoning_effort'] == 'medium'
        assert provider.gpt5_defaults['verbosity'] == 'medium'
    
    def test_generer_reponse_with_gpt5_params(self, mock_openai):
        """Test avec les paramètres spécifiques à GPT-5."""
        provider = GPT5Provider("gpt-5", "test-key")
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Réponse GPT-5"))]
        provider.client.chat.completions.create.return_value = mock_response
        
        response = provider.generer_reponse(
            "Test prompt",
            reasoning_effort="high",
            verbosity="low",
            max_tokens=500
        )
        
        assert response == "Réponse GPT-5"
        
        call_kwargs = provider.client.chat.completions.create.call_args[1]
        assert call_kwargs['reasoning_effort'] == 'high'
        assert call_kwargs['verbosity'] == 'low'
        assert 'temperature' not in call_kwargs  # Supprimé en mode reasoning
    
    def test_generer_reponse_minimal_reasoning(self, mock_openai):
        """Test avec reasoning_effort minimal (garde temperature)."""
        provider = GPT5Provider("gpt-5", "test-key")
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Test"))]
        provider.client.chat.completions.create.return_value = mock_response
        
        provider.generer_reponse(
            "Test",
            reasoning_effort="minimal",
            temperature=0.8
        )
        
        call_kwargs = provider.client.chat.completions.create.call_args[1]
        assert call_kwargs['reasoning_effort'] == 'minimal'
        assert call_kwargs.get('temperature') == 0.8  # Gardé en mode minimal
    
    def test_fallback_on_unsupported_params(self, mock_openai):
        """Test du fallback si reasoning_effort n'est pas supporté."""
        provider = GPT5Provider("gpt-5", "test-key")
        
        # Premier appel échoue avec erreur de paramètre
        provider.client.chat.completions.create.side_effect = [
            Exception("reasoning_effort is not a valid parameter"),
            MagicMock(choices=[MagicMock(message=MagicMock(content="Fallback"))])
        ]
        
        response = provider.generer_reponse("Test", reasoning_effort="high")
        
        assert response == "Fallback"
        assert provider.client.chat.completions.create.call_count == 2
        
        # Vérifier que le second appel n'a pas reasoning_effort
        second_call_kwargs = provider.client.chat.completions.create.call_args_list[1][1]
        assert 'reasoning_effort' not in second_call_kwargs
        assert 'verbosity' not in second_call_kwargs
    
    def test_chatter_with_gpt5_params(self, mock_openai, sample_messages):
        """Test de conversation avec paramètres GPT-5."""
        provider = GPT5Provider("gpt-5", "test-key")
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Réponse raisonnée"))]
        provider.client.chat.completions.create.return_value = mock_response
        
        response = provider.chatter(
            sample_messages,
            reasoning_effort="low",
            verbosity="high"
        )
        
        assert response == "Réponse raisonnée"
        
        call_kwargs = provider.client.chat.completions.create.call_args[1]
        assert call_kwargs['reasoning_effort'] == 'low'
        assert call_kwargs['verbosity'] == 'high'


# =============================================================================
# Tests du provider Anthropic
# =============================================================================

class TestAnthropicProvider:
    """Tests pour AnthropicProvider."""
    
    @pytest.fixture
    def mock_anthropic(self):
        """Mock du module anthropic."""
        with patch('stubs.anthropic') as mock:
            mock.Anthropic = MagicMock()
            yield mock
    
    def test_init(self, mock_anthropic):
        """Test de l'initialisation."""
        provider = AnthropicProvider("claude-3-opus", "test-key")
        assert provider.model_name == "claude-3-opus"
        assert provider.api_key == "test-key"
        mock_anthropic.Anthropic.assert_called_once_with(api_key="test-key")
    
    def test_generer_reponse_success(self, mock_anthropic):
        """Test de génération de réponse réussie."""
        provider = AnthropicProvider("claude-3-opus", "test-key")
        
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Réponse Claude")]
        provider.client.messages.create.return_value = mock_response
        
        response = provider.generer_reponse("Test prompt", temperature=0.5)
        
        assert response == "Réponse Claude"
        provider.client.messages.create.assert_called_once()
        
        call_kwargs = provider.client.messages.create.call_args[1]
        assert call_kwargs['model'] == "claude-3-opus"
        assert 'max_tokens' in call_kwargs  # Toujours requis pour Anthropic
    
    def test_generer_reponse_adds_max_tokens(self, mock_anthropic):
        """Test que max_tokens est ajouté si absent."""
        provider = AnthropicProvider("claude-3-opus", "test-key")
        
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Test")]
        provider.client.messages.create.return_value = mock_response
        
        provider.generer_reponse("Test")
        
        call_kwargs = provider.client.messages.create.call_args[1]
        assert call_kwargs['max_tokens'] == 1000
    
    def test_opus_4_1_parameter_conflict(self, mock_anthropic):
        """Test que Opus 4.1 ne permet pas temperature et top_p ensemble."""
        provider = AnthropicProvider("claude-opus-4-1-20250805", "test-key")
        
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Test")]
        provider.client.messages.create.return_value = mock_response
        
        provider.generer_reponse("Test", temperature=0.5, top_p=0.9)
        
        call_kwargs = provider.client.messages.create.call_args[1]
        assert 'temperature' in call_kwargs
        assert 'top_p' not in call_kwargs
    
    def test_chatter_validates_roles(self, mock_anthropic):
        """Test de validation des rôles dans les messages."""
        provider = AnthropicProvider("claude-3-opus", "test-key")
        
        invalid_messages = [{"role": "system", "content": "Test"}]
        with pytest.raises(ValueError, match="'user' ou 'assistant'"):
            provider.chatter(invalid_messages)
    
    def test_claude4_thinking_parameter(self, mock_anthropic):
        """Test du paramètre thinking pour Claude 4."""
        provider = AnthropicProvider("claude-sonnet-4", "test-key")
        
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Réponse avec thinking")]
        provider.client.messages.create.return_value = mock_response
        
        provider.generer_reponse("Test", thinking_budget=500)
        
        call_kwargs = provider.client.messages.create.call_args[1]
        assert 'thinking' in call_kwargs
        assert call_kwargs['thinking']['type'] == 'enabled'
        assert call_kwargs['thinking']['budget_tokens'] == 500
    
    def test_stop_sequences_mapping(self, mock_anthropic):
        """Test de la conversion stop vers stop_sequences."""
        provider = AnthropicProvider("claude-3-opus", "test-key")
        
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Test")]
        provider.client.messages.create.return_value = mock_response
        
        provider.generer_reponse("Test", stop=["END", "STOP"])
        
        call_kwargs = provider.client.messages.create.call_args[1]
        assert 'stop_sequences' in call_kwargs
        assert call_kwargs['stop_sequences'] == ["END", "STOP"]
        assert 'stop' not in call_kwargs


# =============================================================================
# Tests du provider Google
# =============================================================================

class TestGoogleProvider:
    """Tests pour GoogleProvider."""
    
    @pytest.fixture
    def mock_genai(self):
        """Mock du module google.generativeai."""
        with patch('stubs.genai') as mock:
            mock.configure = MagicMock()
            mock.GenerativeModel = MagicMock()
            yield mock
    
    def test_init(self, mock_genai):
        """Test de l'initialisation."""
        provider = GoogleProvider("gemini-pro", "test-key")
        assert provider.model_name == "gemini-pro"
        assert provider.api_key == "test-key"
        mock_genai.configure.assert_called_once_with(api_key="test-key")
        mock_genai.GenerativeModel.assert_called_once_with("gemini-pro")
    
    def test_generer_reponse_success(self, mock_genai):
        """Test de génération de réponse réussie."""
        provider = GoogleProvider("gemini-pro", "test-key")
        
        mock_response = MagicMock()
        mock_response.text = "Réponse Gemini"
        provider.model.generate_content.return_value = mock_response
        
        response = provider.generer_reponse("Test prompt", temperature=0.8, max_tokens=200)
        
        assert response == "Réponse Gemini"
        provider.model.generate_content.assert_called_once()
        
        call_args = provider.model.generate_content.call_args
        assert call_args[0][0] == "Test prompt"
        
        config = call_args[1]['generation_config']
        assert config['temperature'] == 0.8
        assert config['max_output_tokens'] == 200
    
    def test_parameter_mapping(self, mock_genai):
        """Test du mapping des paramètres vers les noms Google."""
        provider = GoogleProvider("gemini-pro", "test-key")
        
        mock_response = MagicMock()
        mock_response.text = "Test"
        provider.model.generate_content.return_value = mock_response
        
        provider.generer_reponse(
            "Test",
            max_tokens=500,
            top_p=0.9,
            top_k=30,
            stop_sequences=["END"]
        )
        
        config = provider.model.generate_content.call_args[1]['generation_config']
        assert config['max_output_tokens'] == 500
        assert config['top_p'] == 0.9
        assert config['top_k'] == 30
        assert config['stop_sequences'] == ["END"]
    
    def test_chatter_last_message_validation(self, mock_genai, sample_messages):
        """Test que le dernier message doit être de l'utilisateur."""
        provider = GoogleProvider("gemini-pro", "test-key")
        
        invalid_messages = sample_messages[:-1]  # Termine par assistant
        with pytest.raises(ValueError, match="dernier message doit être de l'utilisateur"):
            provider.chatter(invalid_messages)


# =============================================================================
# Tests du ProviderManager
# =============================================================================

class TestProviderManager:
    """Tests pour ProviderManager."""
    
    def test_init_registers_default_providers(self):
        """Test que les providers par défaut sont enregistrés."""
        manager = ProviderManager()
        
        assert OpenAIProvider in manager.providers
        assert GPT5Provider in manager.providers
        assert AnthropicProvider in manager.providers
        assert GoogleProvider in manager.providers
        
        # Vérifier quelques modèles
        assert "gpt-4" in manager.model_to_provider
        assert "gpt-5" in manager.model_to_provider
        assert "claude-3-opus" in manager.model_to_provider
        assert "gemini-pro" in manager.model_to_provider
        
        # Vérifier que GPT-5 utilise le bon provider
        assert manager.model_to_provider["gpt-5"] == GPT5Provider
        assert manager.model_to_provider["gpt-4"] == OpenAIProvider
    
    def test_get_available_models(self):
        """Test de récupération de la liste des modèles."""
        manager = ProviderManager()
        models = manager.get_available_models()
        
        assert isinstance(models, list)
        assert len(models) > 0
        assert "gpt-4" in models
        assert "claude-3-opus" in models
        assert "gemini-pro" in models
        assert models == sorted(models)  # Vérifier le tri
    
    @patch('stubs.openai')
    def test_get_provider_with_key(self, mock_openai):
        """Test de récupération d'un provider avec clé fournie."""
        manager = ProviderManager()
        provider = manager.get_provider("gpt-4", "test-key")
        
        assert isinstance(provider, OpenAIProvider)
        assert provider.model_name == "gpt-4"
        assert provider.api_key == "test-key"
    
    @patch('stubs.openai')
    def test_get_provider_load_key_from_env(self, mock_openai):
        """Test de récupération d'un provider avec clé depuis l'environnement."""
        manager = ProviderManager()
        
        with patch('stubs.load_api_key', return_value="env-key"):
            provider = manager.get_provider("gpt-4")
            
            assert provider.api_key == "env-key"
    
    def test_get_provider_unknown_model(self):
        """Test avec un modèle inconnu."""
        manager = ProviderManager()
        
        with pytest.raises(UnknownModelError, match="Modèle 'unknown-model' non reconnu"):
            manager.get_provider("unknown-model", "key")
    
    def test_get_provider_missing_key(self):
        """Test avec une clé manquante."""
        manager = ProviderManager()
        
        with patch('stubs.load_api_key', side_effect=ValueError("No key")):
            with pytest.raises(ValueError, match="Impossible de charger la clé API"):
                manager.get_provider("gpt-4")
    
    def test_register_provider_valid(self):
        """Test d'enregistrement d'un nouveau provider."""
        manager = ProviderManager()
        
        class CustomProvider(BaseProvider):
            def generer_reponse(self, prompt, **kwargs):
                return "custom"
            def chatter(self, messages, **kwargs):
                return "custom"
        
        manager.register_provider(CustomProvider, ["custom-model-v1", "custom-model-v2"])
        
        assert CustomProvider in manager.providers
        assert "custom-model-v1" in manager.model_to_provider
        assert "custom-model-v2" in manager.model_to_provider
        assert manager.model_to_provider["custom-model-v1"] == CustomProvider
    
    def test_register_provider_invalid_class(self):
        """Test d'enregistrement avec une classe invalide."""
        manager = ProviderManager()
        
        class InvalidProvider:
            pass
        
        with pytest.raises(TypeError, match="doit hériter de BaseProvider"):
            manager.register_provider(InvalidProvider, ["model"])
    
    def test_register_provider_no_models(self):
        """Test d'enregistrement sans modèles."""
        manager = ProviderManager()
        
        class CustomProvider(BaseProvider):
            def generer_reponse(self, prompt, **kwargs):
                pass
            def chatter(self, messages, **kwargs):
                pass
        
        with pytest.raises(ValueError, match="Au moins un modèle"):
            manager.register_provider(CustomProvider, [])
    
    def test_get_default_param(self, mock_config):
        """Test de récupération des paramètres par défaut."""
        with patch('stubs.load_config', return_value=mock_config):
            manager = ProviderManager()
            
            assert manager.get_default_param('temperature') == 0.7
            assert manager.get_default_param('max_tokens') == 1000
            assert manager.get_default_param('nonexistent') is None
    
    def test_get_providers_info(self):
        """Test de récupération des informations sur les providers."""
        manager = ProviderManager()
        info = manager.get_providers_info()
        
        assert isinstance(info, dict)
        assert 'OpenAIProvider' in info
        assert 'AnthropicProvider' in info
        assert 'GoogleProvider' in info
        
        assert isinstance(info['OpenAIProvider'], list)
        assert "gpt-4" in info['OpenAIProvider']


# =============================================================================
# Tests d'intégration
# =============================================================================

class TestIntegration:
    """Tests d'intégration du système complet."""
    
    @patch('stubs.openai')
    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test-key'})
    def test_full_workflow_openai(self, mock_openai):
        """Test du workflow complet avec OpenAI."""
        # Configuration du mock
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Test réussi"))]
        mock_openai.OpenAI.return_value.chat.completions.create.return_value = mock_response
        
        # Utiliser le manager global
        provider = manager.get_provider("gpt-4")
        response = provider.generer_reponse("Test", temperature=0.5)
        
        assert response == "Test réussi"
    
    def test_switching_providers(self):
        """Test du changement de provider."""
        manager_instance = ProviderManager()
        
        # Test avec différents modèles
        models_to_test = [
            ("gpt-4", OpenAIProvider),
            ("claude-3-opus", AnthropicProvider),
            ("gemini-pro", GoogleProvider)
        ]
        
        for model_name, expected_class in models_to_test:
            with patch(f'stubs.{expected_class.__name__}.__init__', return_value=None):
                provider = manager_instance.get_provider(model_name, "test-key")
                assert isinstance(provider, expected_class)


# =============================================================================
# Tests de régression
# =============================================================================

class TestRegression:
    """Tests de régression pour les bugs connus."""
    
    @patch('stubs.anthropic')
    def test_anthropic_always_requires_max_tokens(self, mock_anthropic):
        """Régression: Anthropic requiert toujours max_tokens."""
        provider = AnthropicProvider("claude-3-opus", "test-key")
        
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Test")]
        provider.client.messages.create.return_value = mock_response
        
        # Même sans spécifier max_tokens, il doit être ajouté
        provider.generer_reponse("Test")
        
        call_kwargs = provider.client.messages.create.call_args[1]
        assert 'max_tokens' in call_kwargs
        assert call_kwargs['max_tokens'] > 0
    
    @patch('stubs.openai')
    def test_openai_empty_messages_list(self, mock_openai):
        """Régression: Liste de messages vide."""
        provider = OpenAIProvider("gpt-4", "test-key")
        
        with pytest.raises(ValueError, match="ne peut pas être vide"):
            provider.chatter([])


# =============================================================================
# Point d'entrée pour pytest
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])