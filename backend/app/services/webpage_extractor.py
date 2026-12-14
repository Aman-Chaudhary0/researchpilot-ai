
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup


class WebpageExtractor:
    MAX_CONTENT_LENGTH = 15000
    MAX_RESPONSE_BYTES = 2_000_000
    MAX_REDIRECTS = 5
    TIMEOUT = 20

    REDIRECT_STATUSES = {301, 302, 303, 307, 308}

    HEADERS = {
        "User-Agent": (
            "ResearchPilotAI/1.0 "
            "(research content retrieval)"
        )
    }

    @staticmethod
    def validate_url(url: str) -> None:
        """Allow only HTTP(S) URLs pointing to public IP addresses."""

        parsed = urlsplit(url)

        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Only HTTP and HTTPS URLs are allowed.")

        if not parsed.hostname:
            raise ValueError("URL hostname is missing.")

        if parsed.username or parsed.password:
            raise ValueError("URLs containing credentials are not allowed.")

        hostname = parsed.hostname

        try:
            addresses = {ipaddress.ip_address(hostname)}
        except ValueError:
            try:
                records = socket.getaddrinfo(
                    hostname,
                    None,
                    type=socket.SOCK_STREAM
                )
                addresses = {
                    ipaddress.ip_address(record[4][0])
                    for record in records
                }
            except socket.gaierror as error:
                raise ValueError(
                    f"Could not resolve hostname: {hostname}"
                ) from error

        if not addresses:
            raise ValueError("Hostname has no valid IP addresses.")

        for address in addresses:
            if not address.is_global:
                raise ValueError(
                    "Private or non-public network destinations "
                    "are not allowed."
                )

    @staticmethod
    def extract_text(html: str) -> str:
        """Extract readable text from HTML."""

        soup = BeautifulSoup(html, "lxml")

        for element in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "noscript",
            "svg"
        ]):
            element.decompose()

        title = (
            soup.title.get_text(" ", strip=True)
            if soup.title
            else ""
        )

        main_content = soup.find("main") or soup.find("article")

        if main_content:
            content = main_content.get_text(
                separator=" ",
                strip=True
            )
        else:
            content = (
                soup.body.get_text(separator=" ", strip=True)
                if soup.body
                else soup.get_text(separator=" ", strip=True)
            )

        return " ".join(f"{title} {content}".split())

    def _get_response(
        self,
        client: httpx.Client,
        initial_url: str
    ) -> httpx.Response:
        """Follow redirects only after validating each destination."""

        current_url = initial_url
        visited_urls = set()

        for redirect_count in range(self.MAX_REDIRECTS + 1):
            self.validate_url(current_url)

            if current_url in visited_urls:
                raise ValueError("Redirect loop detected.")

            visited_urls.add(current_url)

            response = client.get(
                current_url,
                follow_redirects=False
            )

            if response.status_code not in self.REDIRECT_STATUSES:
                return response

            location = response.headers.get("location")

            if not location:
                raise ValueError(
                    "Redirect response did not provide a Location header."
                )

            if redirect_count >= self.MAX_REDIRECTS:
                raise ValueError("Maximum redirect limit exceeded.")

            next_url = urljoin(current_url, location)

            # The next iteration validates this destination
            # before making another HTTP request.
            current_url = next_url

        raise ValueError("Maximum redirect limit exceeded.")

    def fetch(self, url: str) -> str:
        """Fetch a webpage and return its readable text."""

        self.validate_url(url)

        with httpx.Client(
            timeout=self.TIMEOUT,
            headers=self.HEADERS,
            follow_redirects=False
        ) as client:
            response = self._get_response(client, url)
            response.raise_for_status()

            content_type = response.headers.get(
                "content-type",
                ""
            ).lower()

            if "text/html" not in content_type:
                raise ValueError(
                    "The URL does not return an HTML webpage."
                )

            if len(response.content) > self.MAX_RESPONSE_BYTES:
                raise ValueError("Webpage is too large to process.")

            html = response.text

        extracted_text = self.extract_text(html)

        if not extracted_text.strip():
            raise ValueError("No readable webpage content found.")

        return extracted_text[:self.MAX_CONTENT_LENGTH]
