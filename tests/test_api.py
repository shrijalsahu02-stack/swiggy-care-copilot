import unittest
from fastapi.testclient import TestClient
from app import app

class TestCareCopilotAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_endpoint(self):
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['status'], 'healthy')

    def test_refund_risk_endpoint(self):
        response = self.client.post(
            '/predict-risk', json={'order_id': 'ORD001627'}
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn('refund_probability', response.json())

    def test_ticket_triage_endpoint(self):
        response = self.client.post(
            '/triage',
            json={'ticket_text': 'My delivery is delayed by 50 minutes.'}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['predicted_category'], 'late_delivery')

    def test_agent_endpoint(self):
        response = self.client.post(
            '/ask',
            json={'message': 'Show order details for ORD003027'}
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn('response', response.json())

    def test_invalid_order_returns_404(self):
        response = self.client.post(
            '/predict-risk', json={'order_id': 'ORD_NOT_FOUND'}
        )
        self.assertEqual(response.status_code, 404)

    def test_empty_ticket_is_rejected(self):
        response = self.client.post(
            '/triage', json={'ticket_text': ''}
        )
        self.assertEqual(response.status_code, 422)

if __name__ == '__main__':
    unittest.main()
