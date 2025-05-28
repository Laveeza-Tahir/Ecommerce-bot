from gql import gql, Client
from gql.transport.aiohttp import AIOHTTPTransport
from typing import Dict, List, Optional
from config import get_settings
import json

settings = get_settings()

class ShopifyClient:
    """Client for interacting with Shopify's Storefront API."""
    
    def __init__(self):
        """Initialize the Shopify GraphQL client."""
        transport = AIOHTTPTransport(
            url=f"https://{settings.SHOPIFY_STORE_URL}/api/graphql.json",
            headers={
                "X-Shopify-Storefront-Access-Token": settings.SHOPIFY_STOREFRONT_ACCESS_TOKEN,
                "Content-Type": "application/json",
            }
        )
        self.client = Client(transport=transport, fetch_schema_from_transport=True)

    async def get_product_by_id(self, product_id: str) -> Dict:
        """Fetch a product by its ID."""
        query = gql("""
            query GetProduct($id: ID!) {
                product(id: $id) {
                    id
                    title
                    description
                    priceRange {
                        minVariantPrice {
                            amount
                            currencyCode
                        }
                    }
                    availableForSale
                    variants(first: 10) {
                        edges {
                            node {
                                id
                                title
                                price {
                                    amount
                                    currencyCode
                                }
                                availableForSale
                            }
                        }
                    }
                }
            }
        """)
        
        result = await self.client.execute_async(
            query,
            variable_values={"id": product_id}
        )
        return result["product"]

    async def search_products(
        self,
        query: str,
        first: int = 10,
        after: Optional[str] = None
    ) -> List[Dict]:
        """Search for products using a query string."""
        query = gql("""
            query SearchProducts($query: String!, $first: Int!, $after: String) {
                products(query: $query, first: $first, after: $after) {
                    edges {
                        node {
                            id
                            title
                            description
                            priceRange {
                                minVariantPrice {
                                    amount
                                    currencyCode
                                }
                            }
                            availableForSale
                        }
                        cursor
                    }
                    pageInfo {
                        hasNextPage
                        endCursor
                    }
                }
            }
        """)
        
        result = await self.client.execute_async(
            query,
            variable_values={
                "query": query,
                "first": first,
                "after": after
            }
        )
        return result["products"]["edges"]
