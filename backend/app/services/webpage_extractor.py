
import ipaddress
import socket

import httpx
from bs4 import BeautifulSoup
from urllib.parse import urlsplit


class WebpageExtractor:

    MAX_CONTENT_LENGTH = 15000
    TIMEOUT = 20

    HEADERS = {
        "User-Agent": (
            "ResearchPilotAI/1.0 "
            "(research content retrieval)"
        )
    }

    @staticmethod
    def validate_url(url: str) -> None:
        """
        Reject unsupported URLs and private network destinations.
        """

        parsed = urlsplit(url)

        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Only HTTP and HTTPS URLs are allowed.")

        if not parsed.hostname:
            raise ValueError("URL hostname is missing.")

        if parsed.username or parsed.password:
            raise ValueError("URLs containing credentials are not allowed.")

        hostname = parsed.hostname

        try:
            addresses = {
                ipaddress.ip_address(hostname)
            }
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
        """
        Extract readable text from HTML.
        """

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
            content = soup.body.get_text(
                separator=" ",
                strip=True
            ) if soup.body else soup.get_text(
                separator=" ",
                strip=True
            )

        text = f"{title}\n\n{content}"

        return " ".join(text.split())

    def fetch(self, url: str) -> str:
        """
        Fetch a webpage and return its readable text.
        """

        self.validate_url(url)

        # Redirects are deliberately disabled in this initial version.
        # Redirect destinations must be validated before following them.
        with httpx.Client(
            timeout=self.TIMEOUT,
            headers=self.HEADERS,
            follow_redirects=False
        ) as client:

            response = client.get(url)

            if response.is_redirect:
                raise ValueError(
                    "Redirect encountered. "
                    "Redirects are not followed in this version."
                )

            response.raise_for_status()

            content_type = response.headers.get(
                "content-type",
                ""
            ).lower()

            if "text/html" not in content_type:
                raise ValueError(
                    "The URL does not return an HTML webpage."
                )

            if len(response.content) > 2_000_000:
                raise ValueError(
                    "Webpage is too large to process."
                )

            html = response.text

        extracted_text = self.extract_text(html)

        if not extracted_text.strip():
            raise ValueError("No readable webpage content found.")

        return extracted_text[:self.MAX_CONTENT_LENGTH]
