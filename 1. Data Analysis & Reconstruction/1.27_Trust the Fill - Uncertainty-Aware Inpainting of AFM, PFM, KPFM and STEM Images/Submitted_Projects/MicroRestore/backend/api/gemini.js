import {endpoint} from '../utils/response.js';
import {postGemini} from '../controllers/imageController.js';
export default endpoint({POST:postGemini});
