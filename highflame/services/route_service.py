import base64
import binascii
import json
import logging
from enum import Enum
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Dict,
    Generator,
    Iterator,
    List,
    Optional,
    Union,
)

import httpx
from botocore.eventstream import EventStreamBuffer
from jsonpath_ng import parse
from jsonpath_ng.exceptions import JsonPathParserError

from highflame.exceptions import (
    BadRequest,
    InternalServerError,
    RateLimitExceededError,
    RouteAlreadyExistsError,
    RouteNotFoundError,
    UnauthorizedError,
)
from highflame.models import HttpMethod, Request, Route, Routes, UnivModelConfig

logger = logging.getLogger(__name__)


class _StreamFormat(Enum):
    EVENT_STREAM = "event_stream"
    SSE = "sse"
    UNKNOWN = "unknown"


_EVENT_STREAM_CONTENT_TYPES = (
    "application/vnd.amazon.eventstream",
    "application/x-amz-eventstream",
)
_SSE_CONTENT_TYPES = (
    "text/event-stream",
    "application/x-ndjson",
)


class RouteService:
    def __init__(self, client):
        self.client = client

    def _process_route_response_ok(self, response: httpx.Response) -> str:
        """Process a successful response from the Highflame API."""
        self._handle_route_response(response)
        return response.text

    def _process_route_response(self, response: httpx.Response) -> Route:
        """Process a response from the Highflame API and return a Route object."""
        self._handle_route_response(response)
        return Route(**response.json())

    def _validate_route_name(self, route_name: str):
        """
        Validate the route name. Raises a ValueError if the route name is empty.

        :param route_name: Name of the route to validate.
        """
        if not route_name:
            raise ValueError("Route name cannot be empty.")

    def _process_route_response_json(self, response: httpx.Response) -> Dict[str, Any]:
        """
        Process a successful response from the Highflame API.
        Parse body into a Dict[str, Any] object and return it.
        This is for Query() requests.
        """
        self._handle_route_response(response)
        return response.json()

    def _handle_route_response(self, response: httpx.Response) -> None:
        """Handle the API response by raising appropriate exceptions."""
        if response.status_code == 400:
            raise BadRequest(response=response)
        elif response.status_code == 409:
            raise RouteAlreadyExistsError(response=response)
        elif response.status_code in (401, 403):
            raise UnauthorizedError(response=response)
        elif response.status_code == 404:
            raise RouteNotFoundError(response=response)
        elif response.status_code == 429:
            raise RateLimitExceededError(response=response)
        elif response.status_code != 200:
            raise InternalServerError(response=response)

    def create_route(self, route) -> str:
        # Accepts dict or Route instance
        if not isinstance(route, Route):
            route = Route.model_validate(route)
        self._validate_route_name(route.name)
        response = self.client._send_request_sync(
            Request(
                method=HttpMethod.POST,
                route=route.name,
                data=route.dict(exclude_none=True),
            )
        )
        return self._process_route_response_ok(response)

    async def acreate_route(self, route) -> str:
        if not isinstance(route, Route):
            route = Route.model_validate(route)
        self._validate_route_name(route.name)
        response = await self.client._send_request_async(
            Request(
                method=HttpMethod.POST,
                route=route.name,
                data=route.dict(exclude_none=True),
            )
        )
        return self._process_route_response_ok(response)

    def get_route(self, route_name: str) -> Route:
        self._validate_route_name(route_name)
        response = self.client._send_request_sync(
            Request(method=HttpMethod.GET, route=route_name)
        )
        return self._process_route_response(response)

    async def aget_route(self, route_name: str) -> Route:
        self._validate_route_name(route_name)
        response = await self.client._send_request_async(
            Request(method=HttpMethod.GET, route=route_name)
        )
        return self._process_route_response(response)

    def list_routes(self) -> List[Route]:
        response = self.client._send_request_sync(
            Request(method=HttpMethod.GET, route="###")
        )
        try:
            response_json = response.json()
            if "error" in response_json:
                return Routes(routes=[])
            else:
                return Routes(routes=response_json)
        except ValueError:
            return Routes(routes=[])

    async def alist_routes(self) -> List[Route]:
        response = await self.client._send_request_async(
            Request(method=HttpMethod.GET, route="###")
        )
        try:
            response_json = response.json()
            if "error" in response_json:
                return Routes(routes=[])
            else:
                return Routes(routes=response_json)
        except ValueError:
            return Routes(routes=[])

    def update_route(self, route) -> str:
        if not isinstance(route, Route):
            route = Route.model_validate(route)
        self._validate_route_name(route.name)
        response = self.client._send_request_sync(
            Request(method=HttpMethod.PUT, route=route.name, data=route.dict())
        )
        self.reload_route(route.name)
        return self._process_route_response_ok(response)

    async def aupdate_route(self, route) -> str:
        if not isinstance(route, Route):
            route = Route.model_validate(route)
        self._validate_route_name(route.name)
        response = await self.client._send_request_async(
            Request(method=HttpMethod.PUT, route=route.name, data=route.dict())
        )
        self.areload_route(route.name)
        return self._process_route_response_ok(response)

    def delete_route(self, route_name: str) -> str:
        self._validate_route_name(route_name)
        response = self.client._send_request_sync(
            Request(method=HttpMethod.DELETE, route=route_name)
        )

        # Reload the route
        self.reload_route(route_name=route_name)
        return self._process_route_response_ok(response)

    async def adelete_route(self, route_name: str) -> str:
        response = await self.client._send_request_async(
            Request(method=HttpMethod.DELETE, route=route_name)
        )

        # Reload the route
        self.areload_route(route_name=route_name)
        return self._process_route_response_ok(response)

    def _detect_stream_format(self, response: httpx.Response) -> _StreamFormat:
        content_type = response.headers.get("content-type", "").lower()
        if any(ct in content_type for ct in _EVENT_STREAM_CONTENT_TYPES):
            return _StreamFormat.EVENT_STREAM
        if any(ct in content_type for ct in _SSE_CONTENT_TYPES):
            return _StreamFormat.SSE
        return _StreamFormat.UNKNOWN

    def _compile_jsonpath(self, stream_response_path: Optional[str]):
        if not stream_response_path:
            return None
        try:
            return parse(stream_response_path)
        except JsonPathParserError:
            logger.warning(
                "Invalid stream_response_path %r; streaming will yield nothing",
                stream_response_path,
            )
            return None

    def _decode_event_stream_payload(self, payload: bytes) -> Optional[Dict[str, Any]]:
        """Decode one event-stream frame payload to a JSON dict.

        Bedrock wraps the model chunk as `{"bytes": "<base64-json>"}`. Some
        providers emit raw JSON. Handle both.
        """
        try:
            outer = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.debug("event-stream payload was not JSON: %s", e)
            return None

        if isinstance(outer, dict) and "bytes" in outer:
            try:
                inner_bytes = base64.b64decode(outer["bytes"])
                return json.loads(inner_bytes)
            except (
                binascii.Error,
                json.JSONDecodeError,
                UnicodeDecodeError,
                TypeError,
            ) as e:
                logger.debug("event-stream inner bytes payload undecodable: %s", e)
                return None

        return outer if isinstance(outer, dict) else None

    def _extract_text(
        self, payload: Optional[Dict[str, Any]], jsonpath_expr
    ) -> Optional[str]:
        """Return the matched text, or None if the path missed entirely.

        An empty-string match is returned as ``""`` (distinct from a miss) so the
        caller can suppress the "did-not-match" warning for legitimate empty
        chunks (e.g. OpenAI streaming keep-alives where ``delta.content == ""``).
        A match whose value is non-string (dict, list, number) is treated as a
        miss with a debug log, since stringifying it would mask a misconfigured
        ``stream_response_path``.
        """
        if payload is None or jsonpath_expr is None:
            return None
        try:
            matches = jsonpath_expr.find(payload)
        except Exception as e:  # jsonpath_ng raises various subclasses
            logger.debug("JSONPath evaluation failed: %s", e)
            return None
        if not matches:
            return None
        val = matches[0].value
        if isinstance(val, str):
            return val
        if val is None:
            return None
        logger.debug(
            "JSONPath matched a non-string value of type %s; treating as miss",
            type(val).__name__,
        )
        return None

    def _iter_event_stream_payloads(
        self, byte_chunks: Iterator[bytes]
    ) -> Iterator[Dict[str, Any]]:
        buffer = EventStreamBuffer()
        for chunk in byte_chunks:
            if not chunk:
                continue
            try:
                buffer.add_data(chunk)
            except Exception as e:
                logger.debug("event-stream framing error: %s", e)
                continue
            for message in buffer:
                decoded = self._decode_event_stream_payload(message.payload)
                if decoded is not None:
                    yield decoded

    async def _aiter_event_stream_payloads(
        self, byte_chunks: AsyncIterator[bytes]
    ) -> AsyncIterator[Dict[str, Any]]:
        buffer = EventStreamBuffer()
        async for chunk in byte_chunks:
            if not chunk:
                continue
            try:
                buffer.add_data(chunk)
            except Exception as e:
                logger.debug("event-stream framing error: %s", e)
                continue
            for message in buffer:
                decoded = self._decode_event_stream_payload(message.payload)
                if decoded is not None:
                    yield decoded

    def _iter_sse_payloads(
        self, lines: Iterator[Union[str, bytes]]
    ) -> Iterator[Dict[str, Any]]:
        for line in lines:
            payload = self._parse_sse_line(line)
            if payload is not None:
                yield payload

    async def _aiter_sse_payloads(
        self, lines: AsyncIterator[Union[str, bytes]]
    ) -> AsyncIterator[Dict[str, Any]]:
        async for line in lines:
            payload = self._parse_sse_line(line)
            if payload is not None:
                yield payload

    def _parse_sse_line(self, line: Union[str, bytes]) -> Optional[Dict[str, Any]]:
        if not line:
            return None
        line_str = line.decode("utf-8") if isinstance(line, bytes) else line
        if not line_str.startswith("data:"):
            return None
        data_str = line_str[len("data:") :].strip()
        if not data_str or data_str == "[DONE]":
            return None
        try:
            return json.loads(data_str)
        except json.JSONDecodeError as e:
            logger.debug("SSE payload was not JSON: %s", e)
            return None

    def _warn_once_on_miss(
        self,
        state: Dict[str, bool],
        payload: Dict[str, Any],
        stream_response_path: Optional[str],
    ) -> None:
        if state.get("warned"):
            return
        state["warned"] = True
        logger.warning(
            "stream_response_path %r did not match any chunk; payload keys=%s. "
            "Check ModelSpec.stream_response_path for this route.",
            stream_response_path,
            sorted(payload.keys()) if isinstance(payload, dict) else type(payload),
        )

    def _stream_text_sync(
        self,
        response: httpx.Response,
        stream_response_path: Optional[str],
    ) -> Generator[str, None, None]:
        jsonpath_expr = self._compile_jsonpath(stream_response_path)
        fmt = self._detect_stream_format(response)
        miss_state: Dict[str, bool] = {"warned": False}

        if fmt == _StreamFormat.EVENT_STREAM:
            payloads = self._iter_event_stream_payloads(response.iter_bytes())
        elif fmt == _StreamFormat.SSE:
            payloads = self._iter_sse_payloads(response.iter_lines())
        else:
            # Unknown content-type: try SSE first (most common), then fall back
            # to event-stream framing on raw bytes if SSE yields nothing.
            logger.debug(
                "Unknown stream content-type %r; attempting SSE parse",
                response.headers.get("content-type"),
            )
            payloads = self._iter_sse_payloads(response.iter_lines())

        for payload in payloads:
            text = self._extract_text(payload, jsonpath_expr)
            if text is None:
                self._warn_once_on_miss(miss_state, payload, stream_response_path)
            elif text:
                yield text

    async def _stream_text_async(
        self,
        response: httpx.Response,
        stream_response_path: Optional[str],
    ) -> AsyncGenerator[str, None]:
        jsonpath_expr = self._compile_jsonpath(stream_response_path)
        fmt = self._detect_stream_format(response)
        miss_state: Dict[str, bool] = {"warned": False}

        if fmt == _StreamFormat.EVENT_STREAM:
            async for payload in self._aiter_event_stream_payloads(
                response.aiter_bytes()
            ):
                text = self._extract_text(payload, jsonpath_expr)
                if text is None:
                    self._warn_once_on_miss(miss_state, payload, stream_response_path)
                elif text:
                    yield text
            return

        if fmt == _StreamFormat.UNKNOWN:
            logger.debug(
                "Unknown stream content-type %r; attempting SSE parse",
                response.headers.get("content-type"),
            )

        async for payload in self._aiter_sse_payloads(response.aiter_lines()):
            text = self._extract_text(payload, jsonpath_expr)
            if text is None:
                self._warn_once_on_miss(miss_state, payload, stream_response_path)
            elif text:
                yield text

    def query_route(
        self,
        route_name: str,
        query_body: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
        stream: bool = False,
        stream_response_path: Optional[str] = None,
    ) -> Union[Dict[str, Any], Generator[str, None, None]]:
        """Query a route synchronously."""
        logger.debug(f"Querying route: {route_name}, stream={stream}")
        self._validate_route_name(route_name)

        response = self.client._send_request_sync(
            Request(
                method=HttpMethod.POST,
                route=route_name,
                is_query=True,
                data=query_body,
                headers=headers,
            )
        )

        if not stream or response.status_code != 200:
            return self._process_route_response_json(response)

        return self._stream_text_sync(response, stream_response_path)

    async def aquery_route(
        self,
        route_name: str,
        query_body: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
        stream: bool = False,
        stream_response_path: Optional[str] = None,
    ) -> Union[Dict[str, Any], AsyncGenerator[str, None]]:
        """Query a route asynchronously."""
        self._validate_route_name(route_name)

        response = await self.client._send_request_async(
            Request(
                method=HttpMethod.POST,
                route=route_name,
                is_query=True,
                data=query_body,
                headers=headers,
            )
        )

        if not stream or response.status_code != 200:
            return self._process_route_response_json(response)

        return self._stream_text_async(response, stream_response_path)

    def reload_route(self, route_name: str) -> str:
        """
        Reload a route
        """
        response = self.client._send_request_sync(
            Request(
                method=HttpMethod.POST,
                route=f"{route_name}/reload",
                data="",
                is_reload=True,
            )
        )
        return response

    async def areload_route(self, route_name: str) -> str:
        """
        Reload a route in an asynchronous way
        """
        response = await self.client._send_request_async(
            Request(
                method=HttpMethod.POST,
                route=f"{route_name}/reload",
                data="",
                is_reload=True,
            )
        )
        return response

    def query_unified_endpoint(
        self,
        provider_name: str,
        endpoint_type: str,
        query_body: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
        query_params: Optional[Dict[str, Any]] = None,
        deployment: Optional[str] = None,
        model_id: Optional[str] = None,
        stream_response_path: Optional[str] = None,
    ) -> Union[Dict[str, Any], Generator[str, None, None], httpx.Response]:
        univ_model_config = UnivModelConfig(
            provider_name=provider_name,
            endpoint_type=endpoint_type,
            deployment=deployment,
            model_id=model_id,
        )

        request = Request(
            method=HttpMethod.POST,
            data=query_body,
            univ_model_config=univ_model_config.__dict__,
            headers=headers,
            query_params=query_params,
        )

        response = self.client._send_request_sync(request)

        # Only parse JSON for application/json responses
        content_type = response.headers.get("content-type", "").lower()
        if "application/json" in content_type:
            return response.json()

        return self._stream_text_sync(response, stream_response_path)

    async def aquery_unified_endpoint(
        self,
        provider_name: str,
        endpoint_type: str,
        query_body: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
        query_params: Optional[Dict[str, Any]] = None,
        deployment: Optional[str] = None,
        model_id: Optional[str] = None,
        stream_response_path: Optional[str] = None,
    ) -> Union[Dict[str, Any], AsyncGenerator[str, None], httpx.Response]:
        univ_model_config = UnivModelConfig(
            provider_name=provider_name,
            endpoint_type=endpoint_type,
            deployment=deployment,
            model_id=model_id,
        )

        request = Request(
            method=HttpMethod.POST,
            data=query_body,
            univ_model_config=univ_model_config.__dict__,
            headers=headers,
            query_params=query_params,
        )
        response = await self.client._send_request_async(request)

        # Only parse JSON for application/json responses
        content_type = response.headers.get("content-type", "").lower()
        if "application/json" in content_type:
            return response.json()

        return self._stream_text_async(response, stream_response_path)
