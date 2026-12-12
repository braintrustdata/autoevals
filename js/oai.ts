import {
  ChatCompletion,
  ChatCompletionMessageParam,
  ChatCompletionTool,
  ChatCompletionToolChoiceOption,
} from "openai/resources";
import { ReasoningEffort } from "openai/resources/shared";
import { AzureOpenAI, OpenAI } from "openai";

export interface CachedLLMParams {
  /**
   Model to use for the completion.
   Note: If using Azure OpenAI, this should be the deployment name..
   */
  model: string;
  messages: ChatCompletionMessageParam[];
  tools?: ChatCompletionTool[];
  tool_choice?: ChatCompletionToolChoiceOption;
  temperature?: number;
  max_tokens?: number;
  reasoning_effort?: ReasoningEffort;
  /**
   * Force the request to use the Responses API, even when the model name does
   * not start with "gpt-5" or "gpt-6". Useful for proxy/internal setups that serve a
   * Responses-only model under a name that doesn't match {@link usesResponsesApi}.
   */
  use_responses_api?: boolean;
  span_info?: {
    spanAttributes?: Record<string, string>;
  };
}

export interface ChatCache {
  get(params: CachedLLMParams): Promise<ChatCompletion | null>;
  set(params: CachedLLMParams, response: ChatCompletion): Promise<void>;
}

export type OpenAIAuth =
  | {
      /** @deprecated Use the `client` option instead */
      openAiApiKey?: string;
      /** @deprecated Use the `client` option instead */
      openAiOrganizationId?: string;
      /** @deprecated Use the `client` option instead */
      openAiBaseUrl?: string;
      /** @deprecated Use the `client` option instead */
      openAiDefaultHeaders?: Record<string, string>;
      /** @deprecated Use the `client` option instead */
      openAiDangerouslyAllowBrowser?: boolean;
      /** @deprecated Use the `client` option instead */
      azureOpenAi?: AzureOpenAiAuth;
      client?: never;
    }
  | {
      client: OpenAI;
      /** @deprecated Use the `client` option instead */
      openAiApiKey?: never;
      /** @deprecated Use the `client` option instead */
      openAiOrganizationId?: never;
      /** @deprecated Use the `client` option instead */
      openAiBaseUrl?: never;
      /** @deprecated Use the `client` option instead */
      openAiDefaultHeaders?: never;
      /** @deprecated Use the `client` option instead */
      openAiDangerouslyAllowBrowser?: never;
      /** @deprecated Use the `client` option instead */
      azureOpenAi?: never;
    };

export interface AzureOpenAiAuth {
  apiKey: string;
  endpoint: string;
  apiVersion: string;
}

export function extractOpenAIArgs<T extends Record<string, unknown>>(
  args: OpenAIAuth & T,
): OpenAIAuth {
  return args.client
    ? { client: args.client }
    : {
        openAiApiKey: args.openAiApiKey,
        openAiOrganizationId: args.openAiOrganizationId,
        openAiBaseUrl: args.openAiBaseUrl,
        openAiDefaultHeaders: args.openAiDefaultHeaders,
        openAiDangerouslyAllowBrowser: args.openAiDangerouslyAllowBrowser,
        azureOpenAi: args.azureOpenAi,
      };
}

const DEFAULT_GATEWAY_URL = "https://gateway.braintrust.dev";

const getGatewayURL = (): string =>
  (process.env.BRAINTRUST_AI_GATEWAY_URL ?? "").trim() || DEFAULT_GATEWAY_URL;

const isGatewayBaseURL = (baseURL: string): boolean => {
  const normalizedBaseURL = baseURL.replace(/\/+$/, "");
  return (
    normalizedBaseURL === DEFAULT_GATEWAY_URL ||
    normalizedBaseURL === getGatewayURL().replace(/\/+$/, "")
  );
};

const resolveOpenAIClient = (options: OpenAIAuth): OpenAI => {
  const {
    openAiApiKey,
    openAiOrganizationId,
    openAiBaseUrl,
    openAiDefaultHeaders,
    openAiDangerouslyAllowBrowser,
    azureOpenAi,
  } = options;

  if (options.client) {
    return options.client;
  }

  if (globalThis.__client) {
    return globalThis.__client;
  }

  if (azureOpenAi) {
    // if not unset will could raise an exception
    delete process.env.OPENAI_BASE_URL;

    return new AzureOpenAI({
      apiKey: azureOpenAi.apiKey,
      endpoint: azureOpenAi.endpoint,
      apiVersion: azureOpenAi.apiVersion,
      defaultHeaders: openAiDefaultHeaders,
      dangerouslyAllowBrowser: openAiDangerouslyAllowBrowser,
    });
  }

  const baseURL =
    openAiBaseUrl || process.env.OPENAI_BASE_URL || getGatewayURL();
  const apiKey =
    openAiApiKey ||
    (isGatewayBaseURL(baseURL)
      ? process.env.BRAINTRUST_API_KEY || process.env.OPENAI_API_KEY
      : process.env.OPENAI_API_KEY || process.env.BRAINTRUST_API_KEY);

  return new OpenAI({
    apiKey,
    organization: openAiOrganizationId,
    baseURL,
    defaultHeaders: openAiDefaultHeaders,
    dangerouslyAllowBrowser: openAiDangerouslyAllowBrowser,
  });
};

const isWrapped = (
  client: OpenAI,
  dangerouslyAllowBrowser?: boolean,
): boolean => {
  const Constructor = Object.getPrototypeOf(client).constructor;
  const clean = new Constructor({
    apiKey: "dummy",
    dangerouslyAllowBrowser,
  });
  return (
    String(client.chat.completions.create) !==
    String(clean.chat.completions.create)
  );
};

export function buildOpenAIClient(options: OpenAIAuth): OpenAI {
  const client = resolveOpenAIClient(options);

  // Extract from deprecated options or client instance
  const dangerouslyAllowBrowser =
    options.openAiDangerouslyAllowBrowser ??
    (client as any)._options?.dangerouslyAllowBrowser;

  // avoid re-wrapping if the client is already wrapped (proxied)
  if (
    globalThis.__inherited_braintrust_wrap_openai &&
    !isWrapped(client, dangerouslyAllowBrowser)
  ) {
    return globalThis.__inherited_braintrust_wrap_openai(client);
  }

  return client;
}

declare global {
  /* eslint-disable no-var */
  var __inherited_braintrust_wrap_openai: ((openai: any) => any) | undefined;
  var __client: OpenAI | undefined;
  var __defaultModel: string | undefined;
  var __defaultEmbeddingModel: string | undefined;
}

export interface InitOptions {
  /**
   * An OpenAI-compatible client to use for all evaluations.
   * This can be an OpenAI client, or any client that implements the OpenAI API
   * (e.g., configured to use the Braintrust Gateway with Anthropic, Gemini, etc.)
   */
  client?: OpenAI;
  /**
   * The default model(s) to use for evaluations when not specified per-call.
   *
   * Can be either:
   * - A string (for backward compatibility): Sets the default completion model only.
   *   Defaults to "gpt-6-luna" if not set.
   * - An object with `completion` and/or `embedding` properties: Allows setting
   *   default models for different evaluation types. Only the specified models
   *   are updated; others remain unchanged.
   *
   * When using non-OpenAI providers via the Braintrust Gateway, set this to
   * the appropriate model string (e.g., "claude-sonnet-4-6").
   *
   * @example
   * // String form (backward compatible)
   * init({ defaultModel: "gpt-6.2-sol" })
   *
   * @example
   * // Object form: set both models
   * init({
   *   defaultModel: {
   *     completion: "claude-sonnet-4-6",
   *     embedding: "text-embedding-3-large"
   *   }
   * })
   *
   * @example
   * // Object form: set only embedding model
   * init({
   *   defaultModel: {
   *     embedding: "text-embedding-3-large"
   *   }
   * })
   */
  defaultModel?:
    | string
    | {
        /**
         * Default model for LLM-as-a-judge evaluations (completion).
         * Defaults to "gpt-6-luna" if not set.
         */
        completion?: string;
        /**
         * Default model for embedding-based evaluations.
         * Defaults to "text-embedding-ada-002" if not set.
         */
        embedding?: string;
      };
}

/**
 * Initialize autoevals with a custom client and/or default models.
 *
 * @example
 * // Using with OpenAI (default)
 * import { init } from "autoevals";
 * import { OpenAI } from "openai";
 *
 * init({ client: new OpenAI() });
 *
 * @example
 * // Using with Anthropic via Braintrust Gateway
 * import { init } from "autoevals";
 * import { OpenAI } from "openai";
 *
 * init({
 *   client: new OpenAI({
 *     apiKey: process.env.BRAINTRUST_API_KEY,
 *     baseURL: process.env.BRAINTRUST_AI_GATEWAY_URL || "https://gateway.braintrust.dev",
 *   }),
 *   defaultModel: {
 *     completion: "claude-sonnet-4-6",
 *     embedding: "text-embedding-3-large",
 *   },
 * });
 *
 * @example
 * // String form (backward compatible)
 * init({ defaultModel: "gpt-6.2-sol" });
 */
export const init = ({ client, defaultModel }: InitOptions = {}) => {
  globalThis.__client = client;
  if (typeof defaultModel === "string") {
    // String form: sets completion model only, resets embedding to default
    globalThis.__defaultModel = defaultModel;
    globalThis.__defaultEmbeddingModel = undefined;
  } else if (defaultModel) {
    // Object form: only update models that are explicitly provided
    if ("completion" in defaultModel) {
      globalThis.__defaultModel = defaultModel.completion;
    }
    if ("embedding" in defaultModel) {
      globalThis.__defaultEmbeddingModel = defaultModel.embedding;
    }
  } else {
    // No defaultModel: reset both to defaults
    globalThis.__defaultModel = undefined;
    globalThis.__defaultEmbeddingModel = undefined;
  }
};

/**
 * Get the configured default completion model, or "gpt-6-luna" if not set.
 */
export const getDefaultModel = (): string => {
  return globalThis.__defaultModel ?? "gpt-6-luna";
};

/**
 * Get the configured default embedding model, or "text-embedding-ada-002" if not set.
 */
export const getDefaultEmbeddingModel = (): string => {
  return globalThis.__defaultEmbeddingModel ?? "text-embedding-ada-002";
};

function usesResponsesApi(model: string): boolean {
  return model.startsWith("gpt-5") || model.startsWith("gpt-6");
}

/**
 * Whether to route the request through the Responses API. GPT-5/6 models require
 * it for function tools, and callers can force it via `useResponsesApi` for
 * proxy/internal setups that serve a Responses-only model under another name.
 */
function isForcedResponsesMode(params: CachedLLMParams): boolean {
  return usesResponsesApi(params.model) || params.use_responses_api === true;
}

export async function cachedChatCompletion(
  params: CachedLLMParams,
  options: { cache?: ChatCache } & OpenAIAuth,
): Promise<ChatCompletion> {
  const openai = buildOpenAIClient(options);

  // Strip use_responses_api so it is never forwarded to either API.
  const { use_responses_api: _useResponsesApi, ...completionParams } = params;

  const fullParams = globalThis.__inherited_braintrust_wrap_openai
    ? {
        ...completionParams,
        span_info: {
          spanAttributes: {
            ...completionParams.span_info?.spanAttributes,
            purpose: "scorer",
          },
        },
      }
    : completionParams;

  // GPT-5 models require the Responses API; callers may also force it.
  if (isForcedResponsesMode(params)) {
    // Convert Chat Completions API params to Responses API params
    const responsesParams: any = {
      model: fullParams.model,
      input: fullParams.messages,
    };

    if (fullParams.tools) {
      // Transform tools from Chat Completions format to Responses API format
      // Chat Completions: { type: "function", function: { name, description, parameters } }
      // Responses API: { type: "function", name, description, parameters } (flattened)
      responsesParams.tools = fullParams.tools.map((tool) => {
        if (tool.type === "function") {
          return {
            type: "function",
            name: tool.function.name,
            description: tool.function.description,
            parameters: tool.function.parameters,
          };
        }
        return tool;
      });
    }
    if (fullParams.tool_choice) {
      // Transform tool_choice format
      // Chat Completions API: { type: "function", function: { name: "..." } }
      // Responses API only accepts: "none", "auto", or "required"
      if (
        typeof fullParams.tool_choice === "object" &&
        fullParams.tool_choice.type === "function"
      ) {
        // Force the model to call a tool (equivalent to specifying a specific function)
        responsesParams.tool_choice = "required";
      } else if (
        fullParams.tool_choice === "auto" ||
        fullParams.tool_choice === "none"
      ) {
        responsesParams.tool_choice = fullParams.tool_choice;
      } else {
        // Default to required for other cases
        responsesParams.tool_choice = "required";
      }
    }
    if (fullParams.temperature !== undefined) {
      responsesParams.temperature = fullParams.temperature;
    }
    // Note: max_tokens is not supported by Responses API
    if (fullParams.reasoning_effort) {
      // The Responses API nests this under reasoning.effort, unlike Chat Completions.
      responsesParams.reasoning = { effort: fullParams.reasoning_effort };
    }
    const response: any = await openai.responses.create(responsesParams);

    // Convert Responses API response to Chat Completions format for compatibility
    // Responses API returns { output: [...], ... } with separate items for text and tool calls
    // Extract text content and tool calls from output array
    let content = null;
    const tool_calls: any[] = [];

    if (response.output && Array.isArray(response.output)) {
      for (const item of response.output) {
        if (item.type === "message") {
          for (const part of item.content) {
            if (part.type === "output_text") {
              content = (content ?? "") + part.text;
            }
          }
        } else if (item.type === "output_text" || item.type === "text") {
          content = item.content || item.text;
        } else if (
          item.type === "function_call" ||
          item.type === "custom_tool_call"
        ) {
          // Convert Responses API tool call format to Chat Completions format
          // Responses API uses 'arguments' directly, not 'input'
          tool_calls.push({
            id: item.call_id,
            type: "function",
            function: {
              name: item.name,
              arguments: item.arguments,
            },
          });
        }
      }
    }

    const chatCompletion: ChatCompletion = {
      id: response.id,
      object: "chat.completion",
      created: response.created || Math.floor(Date.now() / 1000),
      model: response.model,
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            content,
            tool_calls: tool_calls.length > 0 ? tool_calls : undefined,
            refusal: null,
          },
          finish_reason: response.stop_reason || "stop",
          logprobs: null,
        },
      ],
    };

    return chatCompletion;
  }

  return await openai.chat.completions.create(fullParams);
}
